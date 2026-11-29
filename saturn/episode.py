"""Controlled associative-recall episode generation for Saturn experiments."""

from dataclasses import dataclass

import torch
from torch import Tensor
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


def _rewrite_values(initial: Tensor, slots: Tensor, offsets: Tensor, value_count: int) -> Tensor:
    steps = slots.size(1)
    if steps == 1:
        return (initial.gather(1, slots) + offsets).remainder(value_count)
    if (steps + 1) * (value_count - 1) > torch.iinfo(torch.int64).max:
        # Keep the per-write reduction when an unreduced prefix sum can overflow.
        current = initial.clone()
        values = torch.empty_like(offsets)
        for step in range(steps):
            column = slots[:, step:step + 1]
            new_value = (current.gather(1, column) + offsets[:, step:step + 1]).remainder(value_count)
            current.scatter_(1, column, new_value)
            values[:, step:step + 1] = new_value
        return values

    # Sort by address while retaining chronological order within each address.
    by_slot = slots.argsort(dim=1, stable=True)
    grouped_slots = slots.gather(1, by_slot)
    grouped_offsets = offsets.gather(1, by_slot)
    prefix = grouped_offsets.cumsum(dim=1)
    starts = torch.ones_like(grouped_slots, dtype=torch.bool)
    starts[:, 1:] = grouped_slots[:, 1:] != grouped_slots[:, :-1]
    # Positive offsets make the baseline monotonically increasing across groups.
    baseline = torch.where(starts, prefix - grouped_offsets, 0).cummax(dim=1).values
    grouped_values = (initial.gather(1, grouped_slots) + prefix - baseline).remainder(value_count)
    return torch.empty_like(grouped_values).scatter_(1, by_slot, grouped_values)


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
        rewrite_values = _rewrite_values(initial_values, rewrite_slots, value_offsets, value_count)
        positions = torch.arange(bindings, bindings + rewrites, dtype=torch.int64).expand_as(rewrite_slots)
        last_write_idx.scatter_reduce_(1, rewrite_slots, positions, reduce="amax")

        write_keys = torch.cat((initial_keys, rewrite_keys), dim=1)
        write_values = torch.cat((initial_values, rewrite_values), dim=1)
    else:
        write_keys = initial_keys
        write_values = initial_values

    query_slots = torch.rand(
        batch_size, bindings, generator=rng, dtype=torch.float64
    ).argsort(dim=1)[:, :queries]
    query_keys = initial_keys.gather(1, query_slots)
    answer_write_indices = last_write_idx.gather(1, query_slots)
    answers = write_values.gather(1, answer_write_indices)

    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        answers=answers,
        answer_write_indices=answer_write_indices,
    )
