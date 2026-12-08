'''
Unified download / decoding layer for multimodal inputs.

`Session` and the models only accept already-decoded tensors (image `[C, H, W]` float, mel `[num_mel_bins, frames]`),
but callers of `codon.utils.generate.chat` and `codon.utils.service.Service` usually hold file paths,
base64 / data URLs (HTTP requests) or numpy / PIL objects. This module turns all those forms into the
tensors the model expects, and raises a clear error when the model does not declare that modality.

Conventions (consistent with `codon/res/codon.j2`):

    {'type': 'text',  'text': str}
    {'type': 'image', 'image': <tensor | path | data url | base64 | http url | PIL | ndarray>}
    {'type': 'audio', 'audio': <mel tensor | .npy/.pt | wav waveform>}
    {'type': 'video', 'video': <url/path>, 'frames': [{'image': ..., 'timestamp': '0.00'}, ...],
                      'timestamps': [...]}        # per-frame video reuses the vision tower
    {'type': 'action',  'action':  <tensor [T, action_dim]>}     # continuous placeholders
    {'type': 'proprio', 'proprio': <tensor [T, proprio_dim]>}
    {'type': 'tactile', 'tactile': <tensor [T, tactile_dim]>}

Actions / proprioception / touch are tensors already, so this module only decodes video frames, images and audio payloads;
`bbox` / `point` / `ref` / `grasp` / `force` / `camera` / `trajectory` / `waypoint`
such grounding blocks come from the caller as pre-formatted strings; the template wraps the structural tokens, not this module.

OpenAI-style shapes are accepted too: `{'type': 'image_url', 'image_url': {'url': ...}}` and
`{'type': 'input_audio', 'input_audio': {'data': <base64>, 'format': 'wav'}}`.
'''

import base64
import io
import os
import urllib.request
import wave
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image


#: Whisper frontend parameters (matching the DINOv3 / Whisper Tiny tower input conventions)
WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_MAX_FRAMES = 3000          # 30s

#: Image / audio download caps (HTTP or base64) so one request cannot blow up memory
MAX_MEDIA_BYTES = 32 * 1024 * 1024


class UnsupportedModalityError(ValueError):
    '''Raised when the model does not declare the modality capability (or has no encoder tower for it).'''


# ---------------------------------------------------------------- generic payload reading

def _read_bytes(source: Union[str, bytes, bytearray]) -> bytes:
    '''
    str / bytes -> raw bytes.

    A str may be a local file path, `data:<mime>;base64,...` (or bare base64), or an http(s) URL.
    '''
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)

    if not isinstance(source, str):
        raise TypeError(f'cannot read bytes from {type(source).__name__}')

    if os.path.isfile(source):
        with open(source, 'rb') as f:
            return f.read(MAX_MEDIA_BYTES)

    if source.startswith(('http://', 'https://')):
        with urllib.request.urlopen(source, timeout=30) as response:
            return response.read(MAX_MEDIA_BYTES)

    payload = source.split(',', 1)[1] if source.startswith('data:') and ',' in source else source
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError(
            'string payload must be an existing file path, an http(s) URL, '
            'a data URL or a base64 string'
        ) from exc


def _payload_of(item: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    '''Extract the modality payload from a message item (accepting nested forms like `{'image_url': {'url': ...}}`).'''
    for key in keys:
        if key in item and item[key] is not None:
            value = item[key]
            if isinstance(value, dict):
                for inner in ('url', 'data', 'base64', 'audio', 'image', 'mel'):
                    if inner in value:
                        return value[inner]
            return value
    raise ValueError(f'message item is missing any of {keys}: {item!r}')


# ---------------------------------------------------------------- images

def _image_from_tensor(image: torch.Tensor) -> torch.Tensor:
    '''Tensor -> [3, H, W] float. Accepts [C,H,W] / [H,W] / a single-sample [1,C,H,W].'''
    image = image.float()
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim == 2:
        image = image.unsqueeze(0)
    if image.ndim != 3:
        raise ValueError(f'image tensor must be [C, H, W] or [H, W], got {tuple(image.shape)}')

    # HWC: the last dim is channels and the first dim is not
    if image.shape[0] not in (1, 3, 4) and image.shape[-1] in (1, 3, 4):
        image = image.permute(2, 0, 1)

    if image.shape[0] == 1:
        image = image.repeat(3, 1, 1)
    elif image.shape[0] == 4:
        image = image[:3]
    elif image.shape[0] != 3:
        raise ValueError(f'image tensor must have 1 / 3 / 4 channels, got {image.shape[0]}')

    if float(image.max()) > 1.0:
        image = image / 255.0
    return image.contiguous()


def load_image(source: Any) -> torch.Tensor:
    '''
    Normalise every image spelling into `[3, H, W]` float (0..1).

    Args:
        source: torch.Tensor / numpy.ndarray / PIL.Image / bytes / path / base64 / data URL /
            http(s) URL / a `{'url': ...}` dict.

    Returns:
        torch.Tensor: `[3, H, W]`, values in 0..1.
    '''
    if isinstance(source, torch.Tensor):
        return _image_from_tensor(source)

    if isinstance(source, np.ndarray):
        array = source
        if array.ndim == 3 and array.shape[-1] in (1, 3, 4):
            array = array.transpose(2, 0, 1)          # HWC -> CHW
        return _image_from_tensor(torch.from_numpy(np.ascontiguousarray(array)))

    if isinstance(source, Image.Image):
        array = np.array(source.convert('RGB')).transpose(2, 0, 1)
        return _image_from_tensor(torch.from_numpy(np.ascontiguousarray(array)))

    if isinstance(source, dict):
        return load_image(_payload_of(source, ('url', 'data', 'base64', 'image')))

    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(bytes(source))) as image:
            array = np.array(image.convert('RGB')).transpose(2, 0, 1)
        return _image_from_tensor(torch.from_numpy(np.ascontiguousarray(array)))

    if isinstance(source, str):
        return load_image(_read_bytes(source))

    raise TypeError(f'unsupported image payload type: {type(source).__name__}')


# ---------------------------------------------------------------- audio

def _as_mel(tensor: torch.Tensor, num_mel_bins: int, max_frames: int) -> torch.Tensor:
    '''Normalise to [num_mel_bins, frames] (trimming to max_frames on the way).'''
    tensor = tensor.float()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(
            f'mel must be [num_mel_bins, frames], got {tuple(tensor.shape)}'
        )
    if tensor.shape[0] != num_mel_bins:
        if tensor.shape[1] == num_mel_bins:
            tensor = tensor.transpose(0, 1)
        else:
            raise ValueError(
                f'mel has {tensor.shape[0]} bins, expected {num_mel_bins}'
            )
    return tensor[:, :max_frames].contiguous()


def _waveform_to_mel(
    waveform: torch.Tensor,
    sample_rate: int,
    num_mel_bins: int,
    max_frames: int,
) -> torch.Tensor:
    '''Waveform -> Whisper-style log-mel (Slaney mel + log10 clamp). Requires torchaudio.'''
    try:
        import torchaudio
    except ImportError as exc:                    # pragma: no cover - depends on the environment
        raise RuntimeError(
            'waveform audio requires torchaudio; pass a precomputed mel '
            '[num_mel_bins, frames] instead'
        ) from exc

    waveform = waveform.float()
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)           # multichannel -> mono
    if waveform.ndim != 1:
        raise ValueError(f'waveform must be 1D, got {tuple(waveform.shape)}')

    if sample_rate != WHISPER_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform, sample_rate, WHISPER_SAMPLE_RATE
        )

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=WHISPER_SAMPLE_RATE,
        n_fft=WHISPER_N_FFT,
        hop_length=WHISPER_HOP_LENGTH,
        n_mels=num_mel_bins,
        power=2.0,
        mel_scale='slaney',
        norm='slaney',
    )(waveform)
    return torch.log10(mel.clamp(min=1e-10))[:, :max_frames]


def _decode_wav_bytes(data: bytes) -> Optional[Tuple[torch.Tensor, int]]:
    '''
    PCM wav -> ([channels, samples] float, sample_rate), decoded with the stdlib `wave` (no extra dependency).

    Returns None for non-wav / unsupported bit widths so the caller can try other decoders.
    '''
    try:
        with wave.open(io.BytesIO(data), 'rb') as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except Exception:
        return None

    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None or not frames:
        return None

    array = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    if width == 1:
        array = (array - 128.0) / 128.0
    elif width == 2:
        array = array / 32768.0
    else:
        array = array / 2147483648.0

    waveform = torch.from_numpy(array.copy())
    if channels > 1:
        waveform = waveform.view(-1, channels).transpose(0, 1)     # [C, T]
    else:
        waveform = waveform.unsqueeze(0)
    return waveform, int(rate)


def _bytes_to_audio_tensor(data: bytes) -> Tuple[torch.Tensor, int]:
    '''bytes -> (tensor, sample_rate).

    Tries in order: mel array (.npy / .pt) -> PCM wav (stdlib) -> other containers (torchaudio).
    Mel arrays return sample_rate 0, meaning "already mel, no conversion needed".
    '''
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
        return torch.from_numpy(np.ascontiguousarray(array)), 0
    except Exception:
        pass

    try:
        tensor = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        if isinstance(tensor, torch.Tensor):
            return tensor, 0
    except Exception:
        pass

    decoded = _decode_wav_bytes(data)
    if decoded is not None:
        return decoded

    try:
        import torchaudio
    except ImportError as exc:                    # pragma: no cover - depends on the environment
        raise RuntimeError(
            'audio payload is neither a .npy / .pt mel nor a PCM wav and torchaudio '
            'is unavailable; pass a precomputed mel [num_mel_bins, frames] instead'
        ) from exc

    waveform, sample_rate = torchaudio.load(io.BytesIO(data))
    return waveform, int(sample_rate)


def load_mel(
    source: Any,
    *,
    num_mel_bins: int = 80,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    max_frames: int = WHISPER_MAX_FRAMES,
) -> torch.Tensor:
    '''
    Normalise every audio spelling into a `[num_mel_bins, frames]` mel spectrogram.

    Supports: mel tensors / numpy arrays (2D, or `[1, bins, frames]`), `.npy` / `.pt` paths or bytes,
    base64 / data URLs, `{'data': ..., 'format': ...}`, and waveforms (wav etc., needs torchaudio)
    - waveforms go through the Whisper frontend (16k / n_fft 400 / hop 160 / Slaney mel / log10).

    Args:
        source: any of the forms above.
        num_mel_bins: mel dimension, must match the audio tower (80 for Whisper Tiny).
        sample_rate: sample rate of waveform payloads (fallback when the container carries none).
        max_frames: maximum mel frames to keep (Whisper positional limit 1500 -> 3000 frames / 30s).

    Returns:
        torch.Tensor: `[num_mel_bins, frames]`.
    '''
    if isinstance(source, torch.Tensor):
        return _as_mel(source, num_mel_bins, max_frames)

    if isinstance(source, np.ndarray):
        return _as_mel(torch.from_numpy(np.ascontiguousarray(source)), num_mel_bins, max_frames)

    if isinstance(source, dict):
        return load_mel(
            _payload_of(source, ('data', 'audio', 'mel', 'base64', 'url')),
            num_mel_bins=num_mel_bins, sample_rate=sample_rate, max_frames=max_frames,
        )

    if isinstance(source, (bytes, bytearray, str)):
        # path / base64 / data URL / http(s) all become bytes first, then the content decides mel vs waveform
        data = _read_bytes(source)
        tensor, rate = _bytes_to_audio_tensor(data)
        if rate == 0:                              # mel array
            return _as_mel(tensor, num_mel_bins, max_frames)
        return _waveform_to_mel(tensor, rate, num_mel_bins, max_frames)

    raise TypeError(f'unsupported audio payload type: {type(source).__name__}')


# ---------------------------------------------------------------- model capability / session params

def model_modalities(model: Any) -> Dict[str, bool]:
    '''Modality capabilities declared by the model (`supports_image` / `supports_audio` / `supports_video` / `supports_thinking` / `supports_tool`).'''
    capabilities: Dict[str, bool] = {}
    for name in ('image', 'audio', 'video', 'thinking', 'tool'):
        value = getattr(model, f'supports_{name}', False)
        capabilities[name] = bool(value) if isinstance(value, bool) else False
    return capabilities


def modal_config(model: Any) -> Tuple[int, int, int]:
    '''
    Read the multimodal placeholder parameters from a model (text-only models fall back to defaults).

    Returns:
        Tuple[int, int, int]: `(image_patch_size, audio_pool_stride, audio_num_mel_bins)`.
    '''
    def resolve(name: str, default: int) -> int:
        value = getattr(model, name, None)
        return int(value) if isinstance(value, int) and value > 0 else default

    return (
        resolve('image_patch_size', 12),
        resolve('audio_pool_stride', 8),
        resolve('audio_num_mel_bins', 80),
    )


def _media_kind(item: Dict[str, Any]) -> Optional[str]:
    '''Which modality a message item belongs to: 'text' / 'image' / 'audio' / 'video' / None.'''
    item_type = str(item.get('type', '')).lower()
    if item_type in ('image', 'image_url') or 'image_url' in item or 'image' in item:
        return 'image'
    if item_type in ('audio', 'input_audio') or 'audio_url' in item or 'audio' in item:
        return 'audio'
    if item_type in ('video', 'video_url') or 'video_url' in item or 'video' in item:
        return 'video'
    return None


def has_media(messages: List[Dict[str, Any]]) -> Tuple[bool, bool, bool]:
    '''Whether the message carries images / audio / video.'''
    found = [False, False, False]
    for message in messages:
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = _media_kind(item)
            if kind == 'image':
                found[0] = True
            elif kind == 'audio':
                found[1] = True
            elif kind == 'video':
                found[2] = True
    return found[0], found[1], found[2]


def has_video_frames(messages: List[Dict[str, Any]]) -> bool:
    '''Whether the message holds per-frame video (a video item with frames) - such video reuses the vision tower.'''
    for message in messages:
        content = message.get('content')
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if _media_kind(item) == 'video' and item.get('frames'):
                return True
    return False


def _normalize_frames(frames: List[Any]) -> List[Any]:
    '''Decode per-frame video payloads into `{'image': tensor, 'timestamp': ...}` (frames already tensors pass through).'''
    normalized: List[Any] = []
    for frame in frames:
        if isinstance(frame, torch.Tensor):
            normalized.append({'image': frame})
            continue
        if not isinstance(frame, dict):
            normalized.append({'image': load_image(frame)})
            continue

        payload = None
        for key in ('image', 'image_url', 'pixel_values'):
            if frame.get(key) is not None:
                payload = frame[key]
                break
        if payload is None:
            raise ValueError(f'video frame is missing an image payload: {frame!r}')

        rebuilt = dict(frame)
        rebuilt['image'] = payload if isinstance(payload, torch.Tensor) else load_image(payload)
        # a frame's 'image_url' exists only to accept that input spelling; normalise to 'image'
        rebuilt.pop('image_url', None)
        normalized.append(rebuilt)
    return normalized


def normalize_messages(
    messages: List[Dict[str, Any]],
    *,
    image_capab: bool = False,
    audio_capab: bool = False,
    video_capab: bool = False,
    num_mel_bins: int = 80,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    max_frames: int = WHISPER_MAX_FRAMES,
) -> List[Dict[str, Any]]:
    '''
    Decode the media payloads in a message into tensors and verify the model declares the matching capability.

    The returned message keeps the shape `Session.add_message` consumes (`{'type': 'image', 'image': tensor}` /
    `{'type': 'audio', 'audio': mel}`); text and other fields pass through untouched.
    Already-decoded tensors are forwarded as-is (calling repeatedly is safe).

    Raises:
        UnsupportedModalityError: the message carries a modality the model does not declare (or video has no tower).
        ValueError / TypeError: the payload cannot be decoded.
    '''
    normalized: List[Dict[str, Any]] = []

    for message in messages:
        new_message = dict(message)
        content = new_message.get('content')
        if not isinstance(content, list):
            normalized.append(new_message)
            continue

        items: List[Any] = []
        for item in content:
            if not isinstance(item, dict):
                items.append(item)
                continue

            kind = _media_kind(item)
            if kind == 'image':
                if not image_capab:
                    raise UnsupportedModalityError(
                        'this model does not support image input (supports_image=False)'
                    )
                items.append({
                    'type': 'image',
                    'image': load_image(_payload_of(item, ('image', 'image_url'))),
                })
            elif kind == 'audio':
                if not audio_capab:
                    raise UnsupportedModalityError(
                        'this model does not support audio input (supports_audio=False)'
                    )
                items.append({
                    'type': 'audio',
                    'audio': load_mel(
                        _payload_of(item, ('audio', 'audio_url', 'input_audio', 'mel')),
                        num_mel_bins=num_mel_bins,
                        sample_rate=sample_rate,
                        max_frames=max_frames,
                    ),
                })
            elif kind == 'video':
                frames = item.get('frames')
                if frames:
                    # per-frame video reuses the vision tower: frames decode to image tensors, Session appends them in frame order
                    if not image_capab:
                        raise UnsupportedModalityError(
                            'video frames reuse the image tower, but this model does not '
                            'support image input (supports_image=False)'
                        )
                    items.append({**item, 'frames': _normalize_frames(list(frames))})
                elif not video_capab:
                    raise UnsupportedModalityError(
                        'this model does not support video input (supports_video=False); '
                        'pass per-frame images via {\'type\': \'video\', \'frames\': [...]} instead'
                    )
                else:
                    items.append(item)
            else:
                items.append(item)

        new_message['content'] = items
        normalized.append(new_message)

    return normalized
