"""Checkpoint I/O shared by image and audio experiments."""

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch


def extract_model_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    """Load model weights from a direct or pipeline checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state: Optional[Mapping[str, Any]] = None
    if isinstance(checkpoint, Mapping):
        for key in ("model", "model_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                state = value
                break
        if state is None and isinstance(checkpoint.get("payload"), Mapping):
            payload = checkpoint["payload"]
            for key in ("model", "model_state_dict"):
                value = payload.get(key)
                if isinstance(value, Mapping):
                    state = value
                    break
        if (
            state is None
            and checkpoint
            and all(isinstance(value, torch.Tensor) for value in checkpoint.values())
        ):
            state = checkpoint
    if state is None:
        raise SystemExit(f"could not find model weights in checkpoint: {path}")
    cleaned: Dict[str, torch.Tensor] = {}
    for name, value in state.items():
        for prefix in ("module.", "_orig_mod."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        cleaned[name] = value
    return cleaned


def write_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
