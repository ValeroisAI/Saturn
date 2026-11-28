"""Controlled associative-recall episode generation for Saturn experiments."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Episode:
    """Batched synthetic write-rewrite-query episode on CPU int64 tensors."""

    write_keys: Tensor
    write_values: Tensor
    query_keys: Tensor
    answers: Tensor
    answer_write_indices: Tensor


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def make_episode(
    batch_size: int,
    bindings: int,
    rewrites: int,
    queries: int,
    rng: torch.Generator,
    *,
    key_count: int = 64,
    value_count: int = 16,
) -> Episode:
    """Generate a batched causal associative-recall episode with controlled rewrites."""
    batch_size = _require_int("batch_size", batch_size)
    bindings = _require_int("bindings", bindings)
    rewrites = _require_int("rewrites", rewrites)
    queries = _require_int("queries", queries)
    key_count = _require_int("key_count", key_count)
    value_count = _require_int("value_count", value_count)

    if not isinstance(rng, torch.Generator):
        raise TypeError("rng must be a torch.Generator")
    if rng.device.type != "cpu":
        raise ValueError("rng must be a CPU torch.Generator")

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if bindings < 1:
        raise ValueError("bindings must be positive")
    if rewrites < 0:
        raise ValueError("rewrites must be non-negative")
    if queries < 1:
        raise ValueError("queries must be positive")
    if key_count < bindings:
        raise ValueError("key_count must be at least bindings")
    if queries > bindings:
        raise ValueError("queries cannot exceed bindings")
    if value_count < 1:
        raise ValueError("value_count must be positive")
    if rewrites > 0 and value_count < 2:
        raise ValueError("value_count must be at least 2 when rewrites > 0")

    initial_keys = torch.rand(
        batch_size, key_count, generator=rng, dtype=torch.float64
    ).argsort(dim=1)[:, :bindings]
    initial_values = torch.randint(
        value_count, (batch_size, bindings), generator=rng, dtype=torch.int64
    )

    current_values = initial_values.clone()
    last_write_idx = (
        torch.arange(bindings, dtype=torch.int64)
        .unsqueeze(0)
        .expand(batch_size, bindings)
        .clone()
    )

    if rewrites > 0:
        rewrite_slots = torch.randint(
            bindings, (batch_size, rewrites), generator=rng, dtype=torch.int64
        )
        rewrite_keys = initial_keys.gather(1, rewrite_slots)
        value_offsets = torch.randint(
            1, value_count, (batch_size, rewrites), generator=rng, dtype=torch.int64
        )
        rewrite_values = torch.empty((batch_size, rewrites), dtype=torch.int64)

        for step in range(rewrites):
            slot = rewrite_slots[:, step : step + 1]
            prev_val = current_values.gather(1, slot)
            new_val = (prev_val + value_offsets[:, step : step + 1]) % value_count
            current_values.scatter_(1, slot, new_val)
            last_write_idx.scatter_(1, slot, torch.full_like(slot, bindings + step))
            rewrite_values[:, step : step + 1] = new_val

        write_keys = torch.cat((initial_keys, rewrite_keys), dim=1)
        write_values = torch.cat((initial_values, rewrite_values), dim=1)
    else:
        write_keys = initial_keys
        write_values = initial_values

    query_slots = torch.rand(
        batch_size, bindings, generator=rng, dtype=torch.float64
    ).argsort(dim=1)[:, :queries]
    query_keys = initial_keys.gather(1, query_slots)
    answers = current_values.gather(1, query_slots)
    answer_write_indices = last_write_idx.gather(1, query_slots)

    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        answers=answers,
        answer_write_indices=answer_write_indices,
    )
