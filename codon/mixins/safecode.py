from functools import wraps

from codon.utils.safecode import safecode as _safecode


class SafecodeMixin:
    '''Instance-level access to `codon.utils.safecode`.

    `BasicModel`, `BasicLoss` and `BasicPipeline` each used to define the same
    identity wrapper; this mixin keeps a single definition.
    '''

    @wraps(_safecode)
    def safecode(self, length: int = 4, exclude_confusing: bool = False) -> str:
        return _safecode(length=length, exclude_confusing=exclude_confusing)
