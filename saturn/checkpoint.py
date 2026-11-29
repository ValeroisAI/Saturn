"""Versioned checkpoint serialization for Saturn CausalLM models."""

import dataclasses
import os
from typing import Any

import torch

from .model import CausalLM, ModelConfig

CHECKPOINT_VERSION = 1
_ARCHITECTURES = ("reflex", "attention", "delta", "memory_attention")
_MODEL_CONFIG_FIELDS = {f.name: f for f in dataclasses.fields(ModelConfig)}
_REQUIRED_CONFIG_FIELDS = {
    name
    for name, field in _MODEL_CONFIG_FIELDS.items()
    if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
}


def _resolve_target(target: Any) -> Any:
    if isinstance(target, (str, os.PathLike)):
        return os.fspath(target)
    if hasattr(target, "write"):
        if hasattr(target, "seekable") and not target.seekable():
            raise TypeError("checkpoint target stream must be seekable")
        return target
    raise TypeError("checkpoint target must be path-like or a seekable binary stream")


def _resolve_source(source: Any) -> Any:
    if isinstance(source, (str, os.PathLike)):
        return os.fspath(source)
    if hasattr(source, "read"):
        if hasattr(source, "seekable") and not source.seekable():
            raise TypeError("checkpoint source stream must be seekable")
        if hasattr(source, "seek"):
            source.seek(0)
        return source
    raise TypeError("checkpoint source must be path-like or a seekable binary stream")


def save_checkpoint(model: CausalLM, target: Any) -> None:
    """Serialize a CausalLM checkpoint as a versioned primitive dictionary."""
    if not isinstance(model, CausalLM):
        raise TypeError("model must be a CausalLM instance")
    resolved = _resolve_target(target)
    payload = {
        "version": CHECKPOINT_VERSION,
        "architecture": model.architecture,
        "config": dataclasses.asdict(model.config),
        "state_dict": {
            key: tensor.detach().cpu() for key, tensor in model.state_dict().items()
        },
    }
    torch.save(payload, resolved)


def load_checkpoint(source: Any, device: str | torch.device = "cpu") -> CausalLM:
    """Load and validate a versioned CausalLM checkpoint, returning it in eval mode."""
    resolved = _resolve_source(source)
    payload = torch.load(resolved, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dict")

    version = payload.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"invalid checkpoint version metadata: {version!r}")
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported checkpoint version {version}; expected {CHECKPOINT_VERSION}"
        )

    architecture = payload.get("architecture")
    if not isinstance(architecture, str) or architecture not in _ARCHITECTURES:
        raise ValueError(f"unsupported checkpoint architecture: {architecture!r}")

    raw_config = payload.get("config")
    if not isinstance(raw_config, dict) or not all(isinstance(key, str) for key in raw_config):
        raise ValueError("checkpoint config must be a dict with string keys")
    unknown_fields = set(raw_config) - set(_MODEL_CONFIG_FIELDS)
    if unknown_fields:
        raise ValueError(f"unknown ModelConfig fields in checkpoint: {sorted(unknown_fields)}")
    missing_fields = _REQUIRED_CONFIG_FIELDS - set(raw_config)
    if missing_fields:
        raise ValueError(f"missing required ModelConfig fields: {sorted(missing_fields)}")
    config = ModelConfig(**raw_config)

    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict) or not all(
        isinstance(key, str) and isinstance(val, torch.Tensor)
        for key, val in state_dict.items()
    ):
        raise ValueError("checkpoint state_dict must map parameter names to tensors")

    model = CausalLM(config, architecture).to(device)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.eval()
    return model
