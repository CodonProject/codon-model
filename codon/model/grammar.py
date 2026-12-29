'''
Forced JSON sampling (grammar / constrained decoding).

Idea: model "valid JSON" as a character-level incremental state machine ``JSONGrammar``, then use ``TokenVocab``
(tokenizer vocabulary + pre-classified indexes) at each step to compute which tokens still leave a valid JSON prefix;
``Sampler`` then sets every other logit to -inf. Even with random logits the output can always be parsed by
``json.loads``; given a JSON Schema it further constrains key names, required entries,
types and enum values.

Cost control: the vocabulary is pre-split into "plain text tokens" (always valid inside strings / free key names) and
"tokens containing `"` / `\\` / control characters" (only their special suffix is validated), so the common case of a
long string is O(1); other states bucket by first character and only fully validate buckets that can pass.

    from codon.model.grammar import build_json_constraint

    # only guarantees a valid JSON object
    c = build_json_constraint(tokenizer, mode='object', eos_token_id=im_end_id)

    # guarantees JSON that conforms to the schema
    c = build_json_constraint(tokenizer, schema={'type': 'object', 'properties': {...}},
                              eos_token_id=im_end_id)

    model.generate(ids, constraint=c, eos_token_id=im_end_id)          # model level
    for chunk in chat(..., response_format={'type': 'json_object'}):   # utils/generate + service
        ...

## Constraint scope (JSON Schema subset)

Supported:
    type(object / array / string / number / integer / boolean / null),properties,
    required, additionalProperties (bool or sub-schema), enum, const, items,
    minItems / maxItems, minLength / maxLength, and arbitrary nesting depth.
Ignored (pure annotations, no effect on values):
    title / description / default / examples / $schema / $id / $comment / definitions /
    $defs / deprecated / readOnly / writeOnly / format / contentMediaType / contentEncoding.
Explicit errors (``UnsupportedSchemaError`` - never a silent downgrade):
    anyOf / oneOf / allOf / not / $ref / pattern / patternProperties / propertyNames /
    if-then-else / minimum / maximum / exclusiveMinimum / exclusiveMaximum / multipleOf /
    uniqueItems / minProperties / maxProperties / union types (type arrays) / item lists.

## Semantics

* Ending is only allowed once the current value is complete: ``eos`` is masked before the JSON is complete and forced after,
  so max_new_tokens cannot truncate the document mid-way (unless the budget genuinely runs out).
* Bare control characters (< 0x20) are rejected inside strings, matching ``json.loads`` strict mode.
* ``minLength`` / ``maxLength`` count decoded characters (an escape sequence counts as one character).
* enum / const only accept canonical text produced by ``json.dumps(..., ensure_ascii=False)``
  (e.g. objects carry `", "` / `": "` separators).
* A completed document only allows trailing whitespace.
'''

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import torch
import json
import warnings


__all__ = [
    'UnsupportedSchemaError',
    'JSONConstraintError',
    'JSONSpec',
    'JSONGrammar',
    'TokenVocab',
    'JSONConstraint',
    'normalize_schema',
    'build_token_vocab',
    'build_json_constraint',
    'parse_response_format',
    'constraint_from_response_format',
]


class UnsupportedSchemaError(ValueError):
    '''A JSON Schema keyword unsupported by this implementation (raise, never silently ignore).'''


class JSONConstraintError(RuntimeError):
    '''Constrained decoding was fed a token the current grammar does not allow (never on the normal path).'''


# ============================================================================
# JSON Schema (subset) validation and normalisation
# ============================================================================

#: Pure annotation keywords: no effect on values, ignored outright.
_METADATA_KEYWORDS = frozenset({
    'title', 'description', 'default', 'examples', 'example', '$schema', '$id', '$comment',
    'definitions', '$defs', 'deprecated', 'readOnly', 'writeOnly', 'format',
    'contentMediaType', 'contentEncoding',
})

#: Constraint keywords actually supported by this implementation.
_SUPPORTED_KEYWORDS = frozenset({
    'type', 'properties', 'required', 'additionalProperties', 'enum', 'const',
    'items', 'minItems', 'maxItems', 'minLength', 'maxLength',
})

_TYPE_NAMES = frozenset({'object', 'array', 'string', 'number', 'integer', 'boolean', 'null'})

_MODES = ('json', 'object', 'array')


def _require_int(value: Any, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{path} must be an integer, got {type(value).__name__}')
    if value < minimum:
        raise ValueError(f'{path} must be >= {minimum}, got {value}')
    return value


def _json_literal(value: Any) -> str:
    '''Convert an enum / const value into canonical JSON text (the only form the FSM accepts).'''
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'value {value!r} is not representable as JSON: {exc}') from exc


def normalize_schema(schema: Optional[Dict[str, Any]], path: str = '$') -> Optional[Dict[str, Any]]:
    '''Validate and normalise a JSON Schema (the subset supported here).

    Unsupported constraint keywords raise ``UnsupportedSchemaError``; invalid types/values raise ``TypeError`` /
    ``ValueError`` (e.g. "a required key is absent from properties while additionalProperties=false",
    a schema that can never be satisfied).
    '''
    if schema is None:
        return None
    if not isinstance(schema, dict):
        raise TypeError(f'{path} must be a dict (JSON Schema), got {type(schema).__name__}')

    unsupported = sorted(
        key for key in schema
        if key not in _SUPPORTED_KEYWORDS and key not in _METADATA_KEYWORDS
    )
    if unsupported:
        raise UnsupportedSchemaError(
            f'{path}: unsupported JSON Schema keyword(s) {unsupported}; '
            f'supported: {sorted(_SUPPORTED_KEYWORDS)}'
        )

    out: Dict[str, Any] = {}

    type_name = schema.get('type')
    if type_name is not None:
        if isinstance(type_name, (list, tuple, set)):
            raise UnsupportedSchemaError(
                f'{path}.type: union types (type arrays) are not supported; '
                f'use a single type, or enum/const'
            )
        if type_name not in _TYPE_NAMES:
            raise ValueError(
                f'{path}.type: unknown type {type_name!r}; expected one of {sorted(_TYPE_NAMES)}'
            )
        out['type'] = type_name

    if 'const' in schema and 'enum' in schema:
        if schema['const'] not in list(schema['enum']):
            raise ValueError(
                f'{path}: const {schema["const"]!r} is not in enum {schema["enum"]!r} (unsatisfiable)'
            )
    if 'enum' in schema:
        values = schema['enum']
        if not isinstance(values, (list, tuple)) or len(values) == 0:
            raise ValueError(f'{path}.enum must be a non-empty list')
        out['enum'] = list(values)
    if 'const' in schema:
        out['const'] = schema['const']
    for value in ([out['const']] if 'const' in out else out.get('enum', [])):
        _json_literal(value)          # surface unserialisable values early

    if 'properties' in schema:
        props = schema['properties']
        if not isinstance(props, dict):
            raise TypeError(f'{path}.properties must be a dict, got {type(props).__name__}')
        out['properties'] = {
            str(key): normalize_schema(value, f'{path}.properties[{key!r}]')
            for key, value in props.items()
        }

    if 'required' in schema:
        required = schema['required']
        if not isinstance(required, (list, tuple)) or any(not isinstance(k, str) for k in required):
            raise TypeError(f'{path}.required must be a list of strings')
        out['required'] = list(required)

    allow_extra = True
    if 'additionalProperties' in schema:
        extra = schema['additionalProperties']
        if isinstance(extra, bool):
            out['additionalProperties'] = extra
            allow_extra = extra
        elif isinstance(extra, dict):
            out['additionalProperties'] = normalize_schema(extra, f'{path}.additionalProperties')
        else:
            raise TypeError(f'{path}.additionalProperties must be a bool or a schema')

    if allow_extra is False and out.get('required') and 'properties' in out:
        missing = [key for key in out['required'] if key not in out['properties']]
        if missing:
            raise ValueError(
                f'{path}: required key(s) {missing} are not declared in properties while '
                f'additionalProperties is false (unsatisfiable)'
            )

    if 'items' in schema:
        items = schema['items']
        if isinstance(items, (list, tuple)):
            raise UnsupportedSchemaError(
                f'{path}.items: tuple validation (items as a list) is not supported; '
                f'use a single item schema'
            )
        out['items'] = normalize_schema(items, f'{path}.items')

    for key in ('minItems', 'maxItems', 'minLength', 'maxLength'):
        if key in schema:
            out[key] = _require_int(schema[key], f'{path}.{key}')

    if 'minItems' in out and 'maxItems' in out and out['minItems'] > out['maxItems']:
        raise ValueError(f'{path}: minItems > maxItems (unsatisfiable)')
    if 'minLength' in out and 'maxLength' in out and out['minLength'] > out['maxLength']:
        raise ValueError(f'{path}: minLength > maxLength (unsatisfiable)')

    return out


def _literal_candidates(schema: Dict[str, Any]) -> Optional[Tuple[str, ...]]:
    '''Canonical JSON text set for enum / const (None means no enum/const constraint).'''
    if 'const' in schema:
        return (_json_literal(schema['const']),)
    if 'enum' in schema:
        return tuple(dict.fromkeys(_json_literal(value) for value in schema['enum']))
    return None


def _resolve_schema(
    schema: Optional[Dict[str, Any]] = None,
    mode: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    '''Combine (schema, mode) into a normalised root schema.'''
    if mode is not None and mode not in _MODES:
        raise ValueError(f'unknown JSON mode {mode!r}; expected one of {_MODES}')
    if schema is None:
        return None if mode in (None, 'json') else {'type': mode}

    normalized = normalize_schema(schema)
    if mode in (None, 'json'):
        return normalized
    declared = normalized.get('type')
    if declared is not None and declared != mode:
        raise ValueError(f'JSON mode {mode!r} conflicts with schema type {declared!r}')
    out = dict(normalized)
    out['type'] = mode
    return out


# ============================================================================
# Character-level JSON state machine
# ============================================================================

_WS = frozenset(' \t\n\r')
_DIGITS = frozenset('0123456789')
_HEX = frozenset('0123456789abcdefABCDEF')
_ESCAPES = frozenset('"\\/bfnrt')

#: JSON simple escapes -> decoded characters (key matching uses decoded text).
_ESCAPE_CHARS = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}

# _feed return values: ok = character consumed; retry = state switched, feed the same character again;
# complete = the current value just ended (the character does not belong to it), finish then re-feed; fail = invalid.
_OK, _RETRY, _COMPLETE, _FAIL = 'ok', 'retry', 'complete', 'fail'

_ST_VALUE = 'value'
_ST_DONE = 'done'
_ST_OBJ_KEY_OR_END = 'obj_key_or_end'
_ST_OBJ_KEY = 'obj_key'                    # after a comma: keys only, no '}'
_ST_KEY = 'key'
_ST_KEY_ESC = 'key_esc'
_ST_KEY_U = 'key_u'
_ST_OBJ_COLON = 'obj_colon'
_ST_OBJ_VALUE = 'obj_value'
_ST_OBJ_COMMA_OR_END = 'obj_comma_or_end'
_ST_ARR_VALUE_OR_END = 'arr_value_or_end'
_ST_ARR_VALUE = 'arr_value'                # after a comma: values only, no ']'
_ST_ARR_COMMA_OR_END = 'arr_comma_or_end'
_ST_STR = 'str'
_ST_STR_ESC = 'str_esc'
_ST_STR_U = 'str_u'
_ST_ENUM = 'enum'
_ST_LIT = 'lit'
_ST_NUM_SIGN = 'num_sign'
_ST_NUM_ZERO = 'num_zero'
_ST_NUM_INT = 'num_int'
_ST_NUM_DOT = 'num_dot'
_ST_NUM_FRAC = 'num_frac'
_ST_NUM_EXP = 'num_exp'
_ST_NUM_EXP_SIGN = 'num_exp_sign'
_ST_NUM_EXP_DIGITS = 'num_exp_digits'

#: In these number states the value is already complete and may end.
_TERMINABLE_NUM = frozenset({_ST_NUM_ZERO, _ST_NUM_INT, _ST_NUM_FRAC, _ST_NUM_EXP_DIGITS})

#: Value-start position (waiting for a new value).
_VALUE_SLOTS = frozenset({_ST_VALUE, _ST_OBJ_VALUE, _ST_ARR_VALUE_OR_END, _ST_ARR_VALUE})


class JSONGrammar:
    '''Incremental JSON character state machine (with optional JSON Schema constraints).

    Typical usage (driven by ``JSONConstraint``; rarely used directly)::

        g = JSONGrammar({'type': 'object'})
        g.step('{')                 # True
        g.feed_text('"a": 1')       # True
        g.step('}')                 # True
        g.is_complete               # True
        g.document                  # '{"a": 1}'

    ``step`` returning False means the character makes the text no longer a prefix of some valid JSON document;
    the state is rolled back to before that character, so a different character can be tried.
    ``is_complete`` being True means the current text is itself a complete valid JSON document.
    '''

    def __init__(self, schema: Optional[Dict[str, Any]] = None, normalized: bool = False) -> None:
        self.root_schema: Optional[Dict[str, Any]] = (
            schema if normalized else _resolve_schema(schema)
        )
        self.reset()

    # ---- state ----
    def reset(self) -> 'JSONGrammar':
        '''Reset to the start of the document.'''
        self.state: str = _ST_VALUE
        self.stack: List[Tuple] = []
        self.text: Optional[List[str]] = []
        self.failed: bool = False

        self.slot: str = 'top'                  # 'top' / 'obj' / 'arr': slot holding the current value
        self.schema: Optional[Dict[str, Any]] = self.root_schema   # schema for the current value
        self.pending_key: Optional[str] = None  # key whose value is being read in an object

        self.key_decoded: str = ''                # decoded key text (\uXXXX etc. match by decoded value)
        self.key_candidates: Optional[Tuple[str, ...]] = None
        self.hex_digits: str = ''

        self.str_len: int = 0
        self.str_min: int = 0
        self.str_max: Optional[int] = None

        self.hex_left: int = 0
        self.num_frac_ok: bool = True
        self.num_exp_ok: bool = True

        self.lit_target: str = ''
        self.lit_index: int = 0

        self.enum_candidates: Tuple[str, ...] = ()
        self.enum_viable: Tuple[int, ...] = ()
        self.enum_pos: int = 0
        return self

    def clone(self, probe: bool = False) -> 'JSONGrammar':
        '''Copy the current state; with ``probe=True`` no text is recorded (used to test whether a token is legal).'''
        grammar = object.__new__(JSONGrammar)
        grammar.__dict__.update(self.__dict__)
        grammar.stack = list(self.stack)
        grammar.text = None if probe else list(self.text)
        return grammar

    # ---- queries ----
    @property
    def document(self) -> str:
        '''Text generated so far (empty string in probe mode).'''
        return '' if self.text is None else ''.join(self.text)

    @property
    def is_complete(self) -> bool:
        '''Whether the current text is already a complete valid JSON document.'''
        if self.failed:
            return False
        if self.state == _ST_DONE:
            return True
        if self.stack:
            return False                     # unclosed containers remain
        if self.state in _TERMINABLE_NUM:
            return True                      # a top-level number may end in place
        if self.state == _ST_ENUM and self._enum_complete():
            return True
        return False

    def absorbs_plain_text(self) -> bool:
        '''Whether the current state stays in the same state after absorbing any plain-text character.

        Only two states qualify: string contents without a length limit, and free-form key contents.
        This is the premise of the fast vocabulary filter: plain text tokens are always valid here, so only tokens containing
        `"` / `\\` / control characters need validation (and their leading plain text can be skipped).
        '''
        if self.state == _ST_STR:
            return self.str_min == 0 and self.str_max is None
        if self.state == _ST_KEY:
            return self.key_candidates is None
        return False

    # ---- advance ----
    def step(self, ch: str) -> bool:
        '''Consume one character; returning False means it breaks the JSON prefix (state rolled back, retry another character).'''
        if self.failed:
            return False

        snapshot = self.__dict__.copy()
        snapshot['stack'] = list(self.stack)
        snapshot['text'] = None if self.text is None else list(self.text)

        for _ in range(8):
            action = self._feed(ch)
            if action == _OK:
                if self.text is not None:
                    self.text.append(ch)
                return True
            if action == _COMPLETE:
                # character does not belong to the value being closed (e.g. '}' after a number): finish, then re-feed
                self._value_done()
                continue
            if action == _RETRY:
                continue
            break

        self.__dict__.update(snapshot)
        return False

    def feed_text(self, text: str) -> bool:
        '''Consume characters in order; return False as soon as any character is invalid.'''
        for ch in text:
            if not self.step(ch):
                return False
        return True

    # ---- per-state transitions ----
    def _feed(self, ch: str) -> str:
        state = self.state

        if state in _VALUE_SLOTS:
            if state == _ST_ARR_VALUE_OR_END and ch == ']':
                frame = self.stack[-1]
                if frame[3] < frame[4]:      # count < minItems
                    return _FAIL
                return self._close('arr')
            return self._start_value(ch)

        if state == _ST_DONE:
            return _OK if ch in _WS else _FAIL

        if state == _ST_OBJ_KEY_OR_END or state == _ST_OBJ_KEY:
            if ch in _WS:
                return _OK
            if ch == '"':
                return self._begin_key()
            if ch == '}' and state == _ST_OBJ_KEY_OR_END:
                return self._close('obj') if self._required_ok() else _FAIL
            return _FAIL

        if state == _ST_KEY:
            return self._feed_key(ch)
        if state in (_ST_KEY_ESC, _ST_STR_ESC):
            return self._feed_escape(ch)
        if state in (_ST_KEY_U, _ST_STR_U):
            return self._feed_unicode(ch)
        if state == _ST_STR:
            return self._feed_string(ch)

        if state == _ST_OBJ_COLON:
            if ch in _WS:
                return _OK
            if ch != ':':
                return _FAIL
            frame = self.stack[-1]
            props, extra = frame[2], frame[5]
            self.schema = props.get(self.pending_key, extra) if props else extra
            self.slot = 'obj'
            self.state = _ST_OBJ_VALUE
            return _OK

        if state == _ST_OBJ_COMMA_OR_END:
            if ch in _WS:
                return _OK
            if ch == ',':
                frame = self.stack[-1]
                if not frame[6] and not any(key not in frame[4] for key in frame[2]):
                    return _FAIL                # no key names left to write, only '}'
                self.state = _ST_OBJ_KEY          # a comma must be followed by a key, avoiding {"a":1,}
                return _OK
            if ch == '}':
                return self._close('obj') if self._required_ok() else _FAIL
            return _FAIL

        if state == _ST_ARR_COMMA_OR_END:
            if ch in _WS:
                return _OK
            frame = self.stack[-1]
            if ch == ',':
                if frame[5] is not None and frame[3] >= frame[5]:
                    return _FAIL                # maxItems reached, only ']'
                self.schema = frame[2]
                self.slot = 'arr'
                self.state = _ST_ARR_VALUE        # a comma must be followed by an element, avoiding [1,]
                return _OK
            if ch == ']':
                if frame[3] < frame[4]:
                    return _FAIL
                return self._close('arr')
            return _FAIL

        if state == _ST_LIT:
            return self._feed_literal(ch)
        if state == _ST_ENUM:
            return self._feed_enum(ch)
        if state.startswith('num_'):
            return self._feed_number(ch)
        return _FAIL

    def _start_value(self, ch: str) -> str:
        '''Value-start position: the allowed beginnings depend on the schema.'''
        if ch in _WS:
            return _OK

        if self.slot == 'arr' and self.stack:
            frame = self.stack[-1]
            max_items = frame[5]
            if max_items is not None and frame[3] >= max_items:
                return _FAIL

        schema = self.schema or {}
        candidates = _literal_candidates(schema)
        if candidates is not None:
            self.enum_candidates = candidates
            self.enum_viable = tuple(range(len(candidates)))
            self.enum_pos = 0
            self.state = _ST_ENUM
            return _RETRY

        type_name = schema.get('type')

        if ch == '{':
            if type_name not in (None, 'object'):
                return _FAIL
            self._open_object()
            return _OK
        if ch == '[':
            if type_name not in (None, 'array'):
                return _FAIL
            self._open_array()
            return _OK
        if ch == '"':
            if type_name not in (None, 'string'):
                return _FAIL
            self._begin_string()
            return _OK
        if ch in _DIGITS or ch == '-':
            if type_name not in (None, 'number', 'integer'):
                return _FAIL
            integer = type_name == 'integer'
            self.num_frac_ok = not integer
            self.num_exp_ok = not integer
            if ch == '-':
                self.state = _ST_NUM_SIGN
            elif ch == '0':
                self.state = _ST_NUM_ZERO
            else:
                self.state = _ST_NUM_INT
            return _OK
        if ch in ('t', 'f'):
            if type_name not in (None, 'boolean'):
                return _FAIL
            self.lit_target = 'true' if ch == 't' else 'false'
            self.lit_index = 1
            self.state = _ST_LIT
            return _OK
        if ch == 'n':
            if type_name not in (None, 'null'):
                return _FAIL
            self.lit_target = 'null'
            self.lit_index = 1
            self.state = _ST_LIT
            return _OK
        return _FAIL

    def _open_object(self) -> None:
        frame_slot = self.slot
        schema = self.schema or {}
        props = schema.get('properties') or {}
        required = frozenset(schema.get('required') or ())
        extra = schema.get('additionalProperties', True)
        if extra is False:
            extra_schema, allow_extra = None, False
        elif isinstance(extra, dict):
            extra_schema, allow_extra = extra, True
        else:
            extra_schema, allow_extra = None, True
        self.stack.append(('obj', frame_slot, props, required, frozenset(), extra_schema, allow_extra))
        self.state = _ST_OBJ_KEY_OR_END

    def _open_array(self) -> None:
        frame_slot = self.slot
        schema = self.schema or {}
        item_schema = schema.get('items')
        self.stack.append((
            'arr', frame_slot, item_schema,
            0, schema.get('minItems') or 0, schema.get('maxItems'),
        ))
        self.schema = item_schema
        self.slot = 'arr'
        self.state = _ST_ARR_VALUE_OR_END

    def _required_ok(self) -> bool:
        frame = self.stack[-1]
        return frame[3] <= frame[4]

    def _close(self, kind: str) -> str:
        '''Close the innermost container and hand it back to the outer level as a completed value.'''
        if not self.stack:
            return _FAIL
        frame = self.stack.pop()
        if kind == 'obj' and not (frame[3] <= frame[4]):
            self.stack.append(frame)
            return _FAIL
        self.slot = frame[1]
        self._value_done()
        return _OK

    def _value_done(self) -> None:
        '''Current value ends: return to the outer structural state based on its slot.'''
        slot = self.slot
        self.pending_key = None
        self.schema = None
        if slot == 'top':
            self.state = _ST_DONE
        elif slot == 'obj':
            self.state = _ST_OBJ_COMMA_OR_END
        elif slot == 'arr':
            kind, outer_slot, item_schema, count, min_items, max_items = self.stack[-1]
            self.stack[-1] = (kind, outer_slot, item_schema, count + 1, min_items, max_items)
            self.state = _ST_ARR_COMMA_OR_END
        else:
            self.failed = True

    def _begin_string(self) -> None:
        schema = self.schema or {}
        self.str_len = 0
        self.str_min = int(schema.get('minLength') or 0)
        self.str_max = schema.get('maxLength')
        self.state = _ST_STR

    def _add_str_char(self) -> bool:
        '''Consume one more "character" inside a string (an escape sequence counts as one).'''
        if self.str_max is not None and self.str_len >= self.str_max:
            return False
        self.str_len += 1
        return True

    def _feed_string(self, ch: str) -> str:
        if ch == '"':
            if self.str_len < self.str_min:
                return _FAIL
            self._value_done()
            return _OK
        if ch == '\\':
            if self.str_max is not None and self.str_len >= self.str_max:
                return _FAIL
            self.state = _ST_STR_ESC
            return _OK
        if ord(ch) < 0x20:
            return _FAIL
        if not self._add_str_char():
            return _FAIL
        return _OK

    def _begin_key(self) -> str:
        frame = self.stack[-1]
        if frame[6]:                          # allow_extra: free-form key names
            self.key_candidates = None
        else:
            props, seen = frame[2], frame[4]
            candidates = tuple(key for key in props if key not in seen)
            if not candidates:
                    return _FAIL                    # no usable key names left, only '}'
            self.key_candidates = candidates
        self.key_decoded = ''
        self.state = _ST_KEY
        return _OK

    def _push_key_char(self, ch: str) -> str:
        '''Append a decoded key character to the current key and prune by candidate-key prefixes.'''
        if self.key_candidates is not None:
            prefix = self.key_decoded + ch
            if not any(name.startswith(prefix) for name in self.key_candidates):
                return _FAIL
        self.key_decoded += ch
        return _OK

    def _feed_key(self, ch: str) -> str:
        if ch == '"':
            if self.key_candidates is not None and self.key_decoded not in self.key_candidates:
                return _FAIL
            return self._end_key()
        if ch == '\\':
            if self.key_candidates is not None:
                # keys of strict objects must be literal: escape sequences make "raw text -> key" uncontrollable,
                # and mid-way we cannot tell whether it can still reach a candidate key (dead end).
                return _FAIL
            self.state = _ST_KEY_ESC
            return _OK
        if ord(ch) < 0x20:
            return _FAIL
        return self._push_key_char(ch)

    def _end_key(self) -> str:
        key = self.key_decoded
        frame = self.stack[-1]
        props, required, seen, extra, allow_extra = frame[2], frame[3], frame[4], frame[5], frame[6]
        if not allow_extra and key not in props:
            return _FAIL
        self.stack[-1] = ('obj', frame[1], props, required, seen | {key}, extra, allow_extra)
        self.pending_key = key
        self.state = _ST_OBJ_COLON
        return _OK

    def _feed_escape(self, ch: str) -> str:
        in_key = self.state == _ST_KEY_ESC
        if ch in _ESCAPES:
            if in_key:
                self.state = _ST_KEY
                return self._push_key_char(_ESCAPE_CHARS[ch])
            self.state = _ST_STR
            return _OK if self._add_str_char() else _FAIL
        if ch == 'u':
            self.hex_left = 4
            self.hex_digits = ''
            self.state = _ST_KEY_U if in_key else _ST_STR_U
            return _OK
        return _FAIL

    def _feed_unicode(self, ch: str) -> str:
        if ch not in _HEX:
            return _FAIL
        self.hex_digits += ch
        self.hex_left -= 1
        if self.hex_left > 0:
            return _OK
        if self.state == _ST_KEY_U:
            self.state = _ST_KEY
            return self._push_key_char(chr(int(self.hex_digits, 16)))
        self.state = _ST_STR
        return _OK if self._add_str_char() else _FAIL

    def _feed_literal(self, ch: str) -> str:
        target = self.lit_target
        if self.lit_index < len(target) and ch == target[self.lit_index]:
            self.lit_index += 1
            if self.lit_index == len(target):
                self._value_done()
            return _OK
        return _COMPLETE if self.lit_index == len(target) else _FAIL

    def _enum_complete(self) -> bool:
        return any(len(self.enum_candidates[i]) == self.enum_pos for i in self.enum_viable)

    def _feed_enum(self, ch: str) -> str:
        pos = self.enum_pos
        nxt = tuple(
            i for i in self.enum_viable
            if len(self.enum_candidates[i]) > pos and self.enum_candidates[i][pos] == ch
        )
        if nxt:
            self.enum_viable = nxt
            self.enum_pos = pos + 1
            return _OK
        if self._enum_complete():
            return _COMPLETE                 # step() handles _value_done()
        return _FAIL

    def _feed_number(self, ch: str) -> str:
        state = self.state
        if state == _ST_NUM_SIGN:
            if ch == '0':
                self.state = _ST_NUM_ZERO
                return _OK
            if ch in _DIGITS:
                self.state = _ST_NUM_INT
                return _OK
            return _FAIL
        if state == _ST_NUM_ZERO:
            if ch == '.' and self.num_frac_ok:
                self.state = _ST_NUM_DOT
                return _OK
            if ch in 'eE' and self.num_exp_ok:
                self.state = _ST_NUM_EXP
                return _OK
            return _COMPLETE
        if state == _ST_NUM_INT:
            if ch in _DIGITS:
                return _OK
            if ch == '.' and self.num_frac_ok:
                self.state = _ST_NUM_DOT
                return _OK
            if ch in 'eE' and self.num_exp_ok:
                self.state = _ST_NUM_EXP
                return _OK
            return _COMPLETE
        if state == _ST_NUM_DOT:
            if ch in _DIGITS:
                self.state = _ST_NUM_FRAC
                return _OK
            return _FAIL
        if state == _ST_NUM_FRAC:
            if ch in _DIGITS:
                return _OK
            if ch in 'eE' and self.num_exp_ok:
                self.state = _ST_NUM_EXP
                return _OK
            return _COMPLETE
        if state == _ST_NUM_EXP:
            if ch in '+-':
                self.state = _ST_NUM_EXP_SIGN
                return _OK
            if ch in _DIGITS:
                self.state = _ST_NUM_EXP_DIGITS
                return _OK
            return _FAIL
        if state == _ST_NUM_EXP_SIGN:
            if ch in _DIGITS:
                self.state = _ST_NUM_EXP_DIGITS
                return _OK
            return _FAIL
        if state == _ST_NUM_EXP_DIGITS:
            return _OK if ch in _DIGITS else _COMPLETE
        return _FAIL


# ============================================================================
# vocabulary index
# ============================================================================

def _is_plain(ch: str) -> bool:
    '''"Plain text" characters: characters that may appear freely inside a JSON string.'''
    return ord(ch) >= 0x20 and ch != '"' and ch != '\\'


def _restricted_index(text: str) -> int:
    '''Index of the first restricted character (`"` / `\\` / control character); -1 when all plain.'''
    for index, ch in enumerate(text):
        if not _is_plain(ch):
            return index
    return -1


class TokenVocab:
    '''``token -> text`` table for the tokenizer vocabulary plus the indexes needed for per-token validation.

    Only tokens that can safely join text are kept: special tokens, safe_escape, tokens decoding to the replacement
    character (``\\ufffd``, a fragment of a multi-byte character) and empty-text tokens are dropped.

    To make per-step legal-token filtering fast, the vocabulary is pre-split into two classes:

    * plain text tokens (no character is `"` / `\\` / a control character): always valid in grammar states that
      absorb plain text, so no validation is needed;
    * all others: record the position of the first restricted character; in the former state only the suffix is validated.

    Other states validate in first-character buckets, and first-character probing keeps candidates tiny.
    '''

    def __init__(self, texts: Dict[int, str], vocab_size: Optional[int] = None) -> None:
        clean: Dict[int, str] = {}
        for token_id, text in texts.items():
            token_id = int(token_id)
            if not text or '\ufffd' in text:
                continue
            clean[token_id] = text

        self.texts = clean
        self.vocab_size = int(vocab_size) if vocab_size else (max(clean) + 1 if clean else 0)
        self.all_ids: Tuple[int, ...] = tuple(sorted(clean))

        plain: List[int] = []
        restricted: List[Tuple[int, int]] = []
        by_first_char: Dict[str, List[int]] = {}
        for token_id in self.all_ids:
            text = clean[token_id]
            by_first_char.setdefault(text[0], []).append(token_id)
            start = _restricted_index(text)
            if start < 0:
                plain.append(token_id)
            else:
                restricted.append((token_id, start))

        #: Plain text tokens (unconditionally accepted by states that absorb plain text).
        self.plain_ids: Tuple[int, ...] = tuple(plain)
        #: (token_id, index of first restricted character): validation can feed the grammar from that index.
        self.restricted: Tuple[Tuple[int, int], ...] = tuple(restricted)
        self.first_chars: Tuple[str, ...] = tuple(by_first_char)
        self.by_first_char: Dict[str, Tuple[int, ...]] = {
            ch: tuple(ids) for ch, ids in by_first_char.items()
        }

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> 'TokenVocab':
        '''Build from ``PackedTokenizer`` (or anything exposing vocab_size / decode / token_to_id).'''
        size = int(tokenizer.vocab_size)
        banned = set()

        fast = getattr(tokenizer, 'fast_tokenizer', None)
        if fast is not None:
            for token_id in (getattr(fast, 'all_special_ids', None) or []):
                banned.add(int(token_id))
            try:
                banned.update(int(token_id) for token_id in fast.get_added_vocab().values())
            except Exception:
                pass

        escape_name = getattr(tokenizer, 'safe_escape', None)
        if escape_name:
            escape_id = None
            try:
                escape_id = tokenizer.token_to_id(escape_name)
            except Exception:
                escape_id = None
            if escape_id is not None:
                banned.add(int(escape_id))
        escape_id = getattr(tokenizer, 'safe_escape_id', None)
        if escape_id is not None:
            banned.add(int(escape_id))

        texts: Dict[int, str] = {}
        for token_id in range(size):
            if token_id in banned:
                continue
            try:
                text = tokenizer.decode([token_id], skip_special_tokens=False)
            except Exception:
                continue
            if not text or '\ufffd' in text:
                continue
            texts[token_id] = text
        return cls(texts, vocab_size=size)

    def allowed_ids(self, grammar: JSONGrammar) -> List[int]:
        '''All token ids that still leave a valid JSON prefix in the current grammar state.'''
        if grammar.failed:
            return []

        if grammar.absorbs_plain_text():
            out = list(self.plain_ids)
            for token_id, start in self.restricted:
                probe = grammar.clone(probe=True)
                if probe.feed_text(self.texts[token_id][start:]):
                    out.append(token_id)
            return out

        out: List[int] = []
        for ch in self.first_chars:
            probe = grammar.clone(probe=True)
            if not probe.step(ch):
                continue                       # first character not accepted: skip the whole bucket
            for token_id in self.by_first_char[ch]:
                text = self.texts[token_id]
                if len(text) == 1:
                    out.append(token_id)
                    continue
                branch = grammar.clone(probe=True)
                if branch.feed_text(text):
                    out.append(token_id)
        return out


# ============================================================================
# constraint object
# ============================================================================

class JSONConstraint:
    '''Bind ``JSONGrammar`` to ``TokenVocab`` for per-step use by ``Sampler``.

    Each batch row keeps an independent grammar state. Interface:

        mask_logits(logits)    -> return logits with disallowed tokens set to -inf
        apply_forcing(tokens)  -> force eos for rows whose document is complete
        advance(tokens)        -> record the sampled tokens and advance the grammar
    '''

    def __init__(
        self,
        vocab: TokenVocab,
        schema: Optional[Dict[str, Any]] = None,
        mode: Optional[str] = None,
        eos_token_id: Optional[int] = None,
        batch_size: int = 1,
    ) -> None:
        self.vocab = vocab
        self.root_schema = _resolve_schema(schema, mode)
        self.eos_token_id = None if eos_token_id is None else int(eos_token_id)
        self.warned_empty = False
        self._grammars: List[JSONGrammar] = []
        self.reset(batch_size)

    # ---- state ----
    def reset(self, batch_size: Optional[int] = None) -> 'JSONConstraint':
        '''Reset grammar state (one per batch row).'''
        size = int(batch_size) if batch_size else (len(self._grammars) or 1)
        self._grammars = [JSONGrammar(self.root_schema, normalized=True) for _ in range(size)]
        return self

    def _sync(self, batch: int) -> None:
        if len(self._grammars) != batch:
            self.reset(batch)

    @property
    def grammars(self) -> List[JSONGrammar]:
        return list(self._grammars)

    @property
    def is_complete(self) -> bool:
        '''Whether every row has produced a complete JSON document.'''
        return all(grammar.is_complete for grammar in self._grammars)

    def document(self, row: int = 0) -> str:
        '''JSON text generated for row ``row``.'''
        return self._grammars[row].document

    def allowed_token_ids(self, row: int = 0) -> List[int]:
        '''Token ids currently allowed in row ``row`` (only whitespace tokens once complete).'''
        return self.vocab.allowed_ids(self._grammars[row])

    # ---- sampling hooks ----
    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        '''Set logits of disallowed tokens to -inf (does not modify the input).'''
        self._sync(logits.shape[0])
        mask = torch.full(logits.shape, float('-inf'), dtype=logits.dtype, device=logits.device)

        for row, grammar in enumerate(self._grammars):
            if grammar.failed:
                mask[row].fill_(0.0)          # state corrupted: stop constraining this row (advance raises first)
                continue

            ids = self.allowed_token_ids(row)
            if not ids:
                if not self.warned_empty:
                    self.warned_empty = True
                    warnings.warn(
                        'JSON constraint found no legal next token in the vocabulary; '
                        'falling back to unconstrained sampling for that step',
                        RuntimeWarning,
                    )
                mask[row].fill_(0.0)
                continue

            index = torch.tensor(ids, dtype=torch.long, device=logits.device)
            index = index[index < logits.shape[-1]]
            if index.numel() == 0:
                # vocabulary and model output size disagree (or all out of range): leave this row unconstrained to avoid all -inf
                mask[row].fill_(0.0)
                continue
            mask[row, index] = 0.0

        # Write the additive mask in place into the freshly allocated buffer
        # instead of materialising a second full [batch, vocab] tensor.
        mask.add_(logits)
        return mask

    def apply_forcing(self, next_token: torch.Tensor) -> torch.Tensor:
        '''Force eos on rows whose document is complete (unchanged when no eos is configured).'''
        if self.eos_token_id is None:
            return next_token
        self._sync(next_token.shape[0])
        for row, grammar in enumerate(self._grammars):
            if grammar.is_complete:
                next_token[row] = self.eos_token_id
        return next_token

    def advance(self, next_token: torch.Tensor) -> None:
        '''Record the sampled tokens and advance the state (eos / non-text tokens are ignored).'''
        ids = next_token.detach().reshape(-1).tolist() if hasattr(next_token, 'detach') else list(next_token)
        self._sync(len(ids))
        for row, token_id in enumerate(ids):
            token_id = int(token_id)
            if self.eos_token_id is not None and token_id == self.eos_token_id:
                continue
            text = self.vocab.texts.get(token_id)
            if text is None:
                continue
            grammar = self._grammars[row]
            if not grammar.feed_text(text):
                raise JSONConstraintError(
                    f'row {row}: token {token_id} ({text!r}) is not allowed by the current JSON grammar'
                )

    # ---- debugging helpers ----
    def commit_text(self, text: str, row: int = 0) -> None:
        '''Feed a text fragment into one row by hand (tests / replay).'''
        if not self._grammars[row].feed_text(text):
            raise JSONConstraintError(f'row {row}: text {text!r} is not valid JSON prefix')


# ============================================================================
# factory / response_format parsing
# ============================================================================

#: Attribute name for the cached vocabulary (stored on the tokenizer to avoid rebuilding per request).
_VOCAB_CACHE_ATTR = '_codon_json_vocab'


def build_token_vocab(tokenizer: Any) -> TokenVocab:
    '''Build (and cache) the tokenizer vocabulary index.'''
    cached = getattr(tokenizer, _VOCAB_CACHE_ATTR, None)
    if isinstance(cached, TokenVocab):
        return cached
    vocab = TokenVocab.from_tokenizer(tokenizer)
    try:
        setattr(tokenizer, _VOCAB_CACHE_ATTR, vocab)
    except Exception:
        pass
    return vocab


def build_json_constraint(
    tokenizer: Any,
    schema: Optional[Dict[str, Any]] = None,
    mode: Optional[str] = None,
    eos_token_id: Optional[int] = None,
) -> JSONConstraint:
    '''
    Build the constraint object for forced JSON sampling.

    Args:
        tokenizer: ``PackedTokenizer`` (or equivalent), used to read the vocabulary.
        schema (dict, optional): JSON Schema (supported subset); None means only require valid JSON.
        mode (str, optional): 'json' / 'object' / 'array', restricting the top-level value type.
        eos_token_id (int, optional): end token forced once the JSON is complete (usually [im_end]).

    Returns:
        JSONConstraint: pass directly to ``Sampler(constraint=...)`` or ``model.generate(constraint=...)``.
    '''
    return JSONConstraint(
        build_token_vocab(tokenizer),
        schema=schema,
        mode=mode,
        eos_token_id=eos_token_id,
    )


@dataclass
class JSONSpec:
    '''
    Parsed response_format result.

    Attributes:
        schema (dict, optional): normalised JSON Schema; None means no structural constraint.
        mode (str, optional): 'json' / 'object' / 'array'; None means the schema decides.
    '''
    schema: Optional[Dict[str, Any]] = None
    mode: Optional[str] = None


def parse_response_format(response_format: Any) -> Optional[JSONSpec]:
    '''
    Parse an OpenAI-style ``response_format``; None means no JSON constraint.

    Supports ``{'type': 'text'}``, ``{'type': 'json'}``, ``{'type': 'json_object'}``,
    `{'type': 'json_array'}`,`{'type': 'json_schema', 'json_schema': {'schema': {...}}}`,
    plus a bare string (equivalent to ``{'type': ...}``) and ``{'type': 'json_object', 'schema': {...}}``.
    '''
    if response_format is None:
        return None
    if isinstance(response_format, str):
        response_format = {'type': response_format}
    if not isinstance(response_format, dict):
        raise TypeError(
            f'response_format must be a dict or str, got {type(response_format).__name__}'
        )

    kind = response_format.get('type', 'text')
    if kind in (None, 'text', 'none'):
        return None
    if kind == 'json':
        return JSONSpec(None, 'json')
    if kind in ('json_object', 'json_array'):
        mode = 'object' if kind == 'json_object' else 'array'
        schema = response_format.get('schema')
        if schema is None:
            return JSONSpec(None, mode)
        return JSONSpec(_resolve_schema(schema, mode), None)
    if kind == 'json_schema':
        payload = response_format.get('json_schema')
        if isinstance(payload, dict) and 'schema' in payload:
            schema = payload['schema']
        else:
            schema = payload
        if schema is None:
            schema = response_format.get('schema')
        if schema is None:
            raise ValueError("response_format.type='json_schema' requires a json_schema.schema")
        return JSONSpec(_resolve_schema(schema, None), None)

    raise ValueError(
        f'unsupported response_format type {kind!r}; expected one of '
        f"'text', 'json', 'json_object', 'json_array', 'json_schema'"
    )


def constraint_from_response_format(
    tokenizer: Any,
    response_format: Any,
    eos_token_id: Optional[int] = None,
) -> Optional[JSONConstraint]:
    '''Combination of ``parse_response_format`` + ``build_json_constraint``; None means no constraint.'''
    spec = parse_response_format(response_format)
    if spec is None:
        return None
    return build_json_constraint(
        tokenizer,
        schema=spec.schema,
        mode=spec.mode,
        eos_token_id=eos_token_id,
    )
