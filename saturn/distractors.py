"""Standalone key/value pair distractors for filler gaps."""

import torch
from torch import Tensor


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def inject_key_value_pairs(
    filler: Tensor,
    probability: float,
    rng: torch.Generator,
    *,
    key_count: int = 64,
    value_count: int = 16,
) -> tuple[Tensor, Tensor]:
    """Replace random consecutive filler pairs with a key token then a value token.

    Pairs are the non-overlapping positions (0, 1), (2, 3), ... of each row; each is
    selected independently with the given probability. A trailing odd token is kept.
    Returns a new tensor and a boolean mask of shape [batch, time // 2].
    """
    if not isinstance(filler, Tensor) or filler.dim() != 2:
        raise ValueError("filler must be a 2D tensor")
    if filler.dtype != torch.int64 or filler.device.type != "cpu":
        raise TypeError("filler must be a CPU int64 tensor")
    if not isinstance(rng, torch.Generator) or rng.device.type != "cpu":
        raise TypeError("rng must be a CPU torch.Generator")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise TypeError("probability must be a real number")
    if not 0 <= probability <= 1:
        raise ValueError("probability must be within 0..1")
    key_count = _require_int("key_count", key_count)
    value_count = _require_int("value_count", value_count)

    batch, time = filler.shape
    pairs = time // 2
    selected = torch.rand(batch, pairs, generator=rng) < probability
    keys = torch.randint(key_count, (batch, pairs), generator=rng)
    values = key_count + torch.randint(value_count, (batch, pairs), generator=rng)

    noisy = filler.clone()
    even = noisy[:, : 2 * pairs : 2]
    odd = noisy[:, 1 : 2 * pairs : 2]
    even.copy_(torch.where(selected, keys, even))
    odd.copy_(torch.where(selected, values, odd))
    return noisy, selected
