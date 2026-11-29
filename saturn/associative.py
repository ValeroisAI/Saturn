"""Learned key/value retrieval with a fixed-size delta-rule matrix."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def delta_write(state: Tensor, keys: Tensor, values: Tensor, rates: Tensor) -> Tensor:
    """Apply a block of ordered delta updates with a unit triangular solve.

    For each unit key k, the sequential update is S += rate * k (value - kᵀS).
    The lower-triangular Gram matrix accounts for the writes within this block.
    """
    return state + keys.transpose(-1, -2) @ _delta_corrections(state, keys, values, rates)


def _delta_corrections(state: Tensor, keys: Tensor, values: Tensor, rates: Tensor) -> Tensor:
    residual = (values - keys @ state) * rates.unsqueeze(-1)
    if keys.size(-2) > 1:
        lower = (keys @ keys.transpose(-1, -2)).tril(-1) * rates.unsqueeze(-1)
        residual = torch.linalg.solve_triangular(lower, residual, upper=False, unitriangular=True)
    return residual


def delta_read_write(
    state: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return causal reads after each write and the final state of the block."""
    if keys.size(-2) == 1:
        state = delta_write(state, keys, values, rates)
        return queries @ state, state
    corrections = _delta_corrections(state, keys, values, rates)
    transposed = keys.transpose(-1, -2)
    influence = (queries @ transposed).tril()
    return queries @ state + influence @ corrections, state + transposed @ corrections


def delta_scan(
    state: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor, chunk: int,
    *, half_life: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Project block-local interactions in parallel, then carry state in order."""
    steps = keys.size(1)
    if steps <= chunk:
        if half_life is not None:
            if steps == 1:
                return delta_read_write(state * 2 ** (-1 / half_life), keys, values, queries, rates)
            powers = decay_powers(steps, keys, half_life)
            reads, final = delta_read_write(state, keys, values / powers[:, None], queries, rates)
            return reads * powers[:, None], final * powers[-1]
        return delta_read_write(state, keys, values, queries, rates)
    reads, state, _ = _delta_scan_blocks(state, keys, values, queries, rates, chunk, (), half_life)
    return reads, state


def decay_powers(steps: int, reference: Tensor, half_life: float) -> Tensor:
    """Return the retained fractions after one through steps tokens."""
    positions = torch.arange(1, steps + 1, device=reference.device, dtype=reference.dtype)
    return torch.exp2(-positions / half_life)


def delta_scan_with_snapshots(
    state: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor, chunk: int,
    positions: tuple[int, ...], *, half_life: float | None = None,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Return causal reads and states after the requested token counts."""
    steps = keys.size(1)
    if not positions or any(
        not before < after <= steps for before, after in zip((0, *positions), positions)
    ):
        raise ValueError("snapshot positions must be increasing token counts within the sequence")
    reads, _, snapshots = _delta_scan_blocks(
        state, keys, values, queries, rates, min(chunk, steps), positions, half_life,
    )
    return reads, snapshots


def _delta_scan_blocks(
    state: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor, chunk: int,
    positions: tuple[int, ...], half_life: float | None,
) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
    steps = keys.size(1)

    padding = (-steps) % chunk
    if padding:
        keys, values, queries = (F.pad(tensor, (0, 0, 0, padding)) for tensor in (keys, values, queries))
        rates = F.pad(rates, (0, padding))
    keys, values, queries, rates = (
        tensor.unflatten(1, (-1, chunk)) for tensor in (keys, values, queries, rates)
    )
    powers = decay_powers(chunk, keys, half_life) if half_life is not None else None
    if powers is not None:
        # Dividing local state and payloads by the cumulative decay reuses the delta solve.
        values = values / powers[:, None]
    features = torch.cat((keys, queries), dim=-2)
    transposed = keys.transpose(-1, -2)
    gram, influence = (features @ transposed).split(chunk, dim=-2)
    lower = gram.tril(-1) * rates.unsqueeze(-1)
    influence = influence.tril()

    reads = []
    snapshots = []
    pending = iter(positions)
    position = next(pending, None)
    blocks = zip(
        features.unbind(1), values.unbind(1), rates.unbind(1), lower.unbind(1),
        influence.unbind(1), transposed.unbind(1),
    )
    for block, (feature, value, rate, matrix, score, key_t) in enumerate(blocks):
        key_read, query_read = (feature @ state).split(chunk, dim=-2)
        residual = (value - key_read) * rate.unsqueeze(-1)
        corrections = torch.linalg.solve_triangular(matrix, residual, upper=False, unitriangular=True)
        reads.append(torch.baddbmm(query_read, score, corrections))
        incoming = state
        state = torch.baddbmm(incoming, key_t, corrections)
        start = block * chunk
        end = start + chunk
        if powers is not None:
            state = state * powers[min(end, steps) - start - 1]
        while position is not None and position <= end:
            width = position - start
            # The triangular solve makes these corrections independent of later writes.
            snapshot = state
            if width < chunk:
                snapshot = torch.baddbmm(incoming, key_t[:, :, :width], corrections[:, :width])
                if powers is not None:
                    snapshot = snapshot * powers[width - 1]
            snapshots.append(snapshot)
            position = next(pending, None)
    output = torch.cat(reads, dim=1)
    if powers is not None:
        output = output * powers.repeat(len(reads))[:, None]
    return output[:, :steps], state, tuple(snapshots)


def delta_read_packed(
    state: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor, positions: Tensor,
) -> tuple[Tensor, Tensor]:
    """Skip known-zero writes while preserving their original causal positions."""
    keys = keys.index_select(1, positions)
    values = values.index_select(1, positions)
    rates = rates.index_select(1, positions)
    corrections = _delta_corrections(state, keys, values, rates)
    transposed = keys.transpose(-1, -2)
    before_write = torch.arange(queries.size(1), device=queries.device)[:, None] < positions[None, :]
    influence = (queries @ transposed).masked_fill(before_write, 0)
    return queries @ state + influence @ corrections, state + transposed @ corrections


def delta_read_grouped(
    state: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor,
    positions: Tensor, chunk: int,
) -> tuple[Tensor, Tensor]:
    """Apply bounded groups of active writes while reading every original token."""
    if positions.numel() <= chunk:
        return delta_read_packed(state, keys, values, queries, rates, positions)

    # The query at the next group's first write belongs in that group.
    boundaries = [0, *positions[chunk::chunk].tolist(), queries.size(1)]
    reads = []
    for group, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        window = slice(start, end)
        active = positions[group * chunk:(group + 1) * chunk] - start
        output, state = delta_read_packed(
            state, keys[:, window], values[:, window], queries[:, window], rates[:, window], active,
        )
        reads.append(output)
    return torch.cat(reads, dim=1), state


class AssociativeRecall(nn.Module):
    """Compare readers with common learned features and explicit write events.

    An episode writes a prefix, then reads its state for every query. Keys use
    the same embedding at write and query time. Values never enter a query.
    """

    def __init__(
        self, architecture: str, key_count: int = 64, value_count: int = 16,
        width: int = 32, write_chunk: int = 32, value_width: int | None = None,
    ):
        super().__init__()
        if architecture not in ("attention", "sum", "delta"):
            raise ValueError(f"unknown associative architecture: {architecture}")
        value_width = width if value_width is None else value_width
        if min(key_count, value_count, width, write_chunk, value_width) < 1:
            raise ValueError("embedding dimensions and write_chunk must be positive")
        self.architecture = architecture
        self.write_chunk = write_chunk
        self.keys = nn.Embedding(key_count, width)
        self.values = nn.Embedding(value_count, value_width)
        self.classify = nn.Linear(value_width, value_count)
        if architecture == "attention":
            self.recency = nn.Parameter(torch.tensor(0.0))
        if architecture == "delta":
            self.write_logit = nn.Parameter(torch.tensor(2.0))

    def _addresses(self, key_ids: Tensor) -> Tensor:
        return F.normalize(self.keys(key_ids), dim=-1)

    def _write(self, keys: Tensor, values: Tensor, state: Tensor | None = None) -> Tensor:
        if self.architecture == "sum":
            update = keys.transpose(-1, -2) @ values
            return update if state is None else state + update
        if state is None:
            state = keys.new_zeros(keys.size(0), keys.size(-1), values.size(-1))
        rates = self.write_logit.sigmoid().expand(keys.size(0), keys.size(1))
        for key_block, value_block, rate_block in zip(
            keys.split(self.write_chunk, dim=1),
            values.split(self.write_chunk, dim=1),
            rates.split(self.write_chunk, dim=1),
        ):
            state = delta_write(state, key_block, value_block, rate_block)
        return state

    def write(self, key_ids: Tensor, value_ids: Tensor, state: Tensor | None = None) -> Tensor:
        """Return the updated matrix for a batch of causal write streams."""
        if self.architecture == "attention":
            raise ValueError("fixed-size write state is available for sum and delta")
        return self._write(self._addresses(key_ids), self.values(value_ids), state)

    def read(self, query_ids: Tensor, state: Tensor) -> Tensor:
        """Project the fixed-size state to value logits for each query."""
        if self.architecture == "attention":
            raise ValueError("fixed-size read state is available for sum and delta")
        return self.classify(self._addresses(query_ids) @ state)

    def _attention(self, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        # Add a learned relative recency term through an extra Q/K dimension.
        steps = keys.size(1)
        positions = torch.arange(steps, dtype=keys.dtype, device=keys.device) / steps
        bias = (self.recency * positions).expand(keys.size(0), steps).unsqueeze(-1)
        keys = torch.cat((keys, bias), dim=-1)
        queries = F.pad(queries, (0, 1), value=1)
        value_width = values.size(-1)
        common_width = max(keys.size(-1), value_width)
        address_padding = common_width - keys.size(-1)
        if address_padding:
            keys, queries = (F.pad(tensor, (0, address_padding)) for tensor in (keys, queries))
        values = F.pad(values, (0, common_width - value_width))
        retrieved = F.scaled_dot_product_attention(
            queries.unsqueeze(1), keys.unsqueeze(1), values.unsqueeze(1), scale=12.0,
        )
        return retrieved.squeeze(1)[..., :value_width]

    def forward(self, write_keys: Tensor, write_values: Tensor, query_keys: Tensor) -> Tensor:
        if self.architecture == "attention":
            retrieved = self._attention(
                self._addresses(query_keys), self._addresses(write_keys), self.values(write_values),
            )
            return self.classify(retrieved)
        return self.read(query_keys, self.write(write_keys, write_values))
