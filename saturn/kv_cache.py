"""Bounded and append-only KV storage for cached self-attention."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


def window_attention(
    q: Tensor, k: Tensor, v: Tensor, window: int, *, scale: float | None = None,
) -> Tensor:
    """Read the current token and up to window - 1 predecessors per query."""
    batch, heads, steps, width = q.shape
    prior = k.size(2) - steps
    if prior >= window:
        k, v = k[:, :, prior - window + 1:], v[:, :, prior - window + 1:]
        prior = window - 1
    if steps == 1:
        if q.device.type == "cpu" and v.size(-1) < width:
            value_width = v.size(-1)
            padded = F.pad(v, (0, width - value_width))
            return F.scaled_dot_product_attention(q, k, padded, scale=scale)[..., :value_width]
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    if not prior and steps <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)

    # Batch overlapping key spans so no attention call sees the full context.
    window = min(window, k.size(2))
    block = min(steps, window, 64)
    span = block + window - 1
    left, right = window - 1 - prior, (-steps) % block
    if right:
        q = F.pad(q, (0, 0, 0, right))
    blocks = q.size(2) // block
    q = q.unflatten(2, (blocks, block)).transpose(1, 2).flatten(0, 1)

    def pack(tensor: Tensor) -> Tensor:
        if left or right:
            tensor = F.pad(tensor, (0, 0, left, right))
        return tensor.unfold(2, span, block).permute(0, 2, 1, 4, 3).flatten(0, 1)

    value_width = v.size(-1)
    if value_width < width:
        v = F.pad(v, (0, width - value_width))
    columns = torch.arange(span, device=q.device)
    rows = torch.arange(block, device=q.device)[:, None]
    # Query i aligns with column i + window - 1 in each packed key span.
    mask = (columns >= rows) & (columns < rows + window)
    if left:
        starts = torch.arange(blocks, device=q.device)[:, None] * block
        valid = starts + columns >= left
        mask = (mask & valid[:, None, :]).repeat(batch, 1, 1).unsqueeze(1)
    reads = F.scaled_dot_product_attention(q, pack(k), pack(v), attn_mask=mask, scale=scale)
    return reads.unflatten(0, (batch, blocks)).transpose(1, 2).flatten(2, 3)[:, :, :steps, :value_width]


@dataclass
class LayerKV:
    capacity: int
    compact_values: bool = False
    keys: Tensor | None = None
    values: Tensor | None = None
    history: Tensor | None = None
    window: int | None = None

    def attend(
        self, q: Tensor, k: Tensor, v: Tensor, position: int, *, scale: float | None = None,
        value_width: int | None = None,
    ) -> Tensor:
        end = position + k.size(2)
        stored_values = v[..., :value_width] if self.compact_values and value_width is not None else v
        if self.window is not None:
            return self._attend_window(q, k, stored_values, scale)
        if self.keys is None:
            self.keys, self.values = (
                k.new_empty(k.size(0), k.size(1), self.capacity, k.size(-1)),
                v.new_empty(v.size(0), v.size(1), self.capacity, stored_values.size(-1)),
            )
        if self.keys.device != k.device or self.keys.dtype != k.dtype:
            raise ValueError("cache device or precision changed; start a new cache")
        if position == 0 and self.keys.size(0) != k.size(0):
            raise ValueError("cache batch size changed; start a new cache")
        self.keys[:, :, position:end].copy_(k)
        self.values[:, :, position:end].copy_(stored_values)
        if position == 0:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)

        k, v = self.keys[:, :, :end], self.values[:, :, :end]
        mask = None
        if q.size(2) > 1:
            queries = torch.arange(position, end, device=q.device)
            keys = torch.arange(end, device=q.device)
            mask = keys[None, :] <= queries[:, None]
            # Equal head dimensions preserve the fused prefill path where available.
            if v.size(-1) != q.size(-1):
                v = F.pad(v, (0, q.size(-1) - v.size(-1)))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    def _attend_window(self, q: Tensor, k: Tensor, v: Tensor, scale: float | None) -> Tensor:
        if self.keys is not None:
            if self.keys.device != k.device or self.keys.dtype != k.dtype:
                raise ValueError("cache device or precision changed; start a new cache")
            if self.keys.size(2):
                k = torch.cat((self.keys, k), dim=2)
                v = torch.cat((self.values, v), dim=2)
        reads = window_attention(q, k, v, self.window, scale=scale)
        start = max(0, k.size(2) - (self.window - 1))
        self.keys = k[:, :, start:].clone(memory_format=torch.contiguous_format)
        self.values = v[:, :, start:].clone(memory_format=torch.contiguous_format)
        return reads

    def storage_bytes(self, length: int) -> int:
        tensors = () if self.keys is None else (self.keys[:, :, :length], self.values[:, :, :length])
        if self.history is not None:
            tensors += (self.history,)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class AttentionCache:
    """State for one batch and one model until the configured capacity."""

    def __init__(
        self, owner: torch.nn.Module, capacity: int, layer_count: int, *, compact_values: bool,
        window: int | None = None,
    ):
        self._owner = owner
        self._capacity = capacity
        self._position = 0
        self._batch_size = None
        self._layers = tuple(
            LayerKV(capacity, compact_values=compact_values, window=window) for _ in range(layer_count)
        )

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def position(self) -> int:
        return self._position

    @property
    def tensor_bytes(self) -> int:
        """Allocated cache and local-history bytes, including reserved positions."""
        return sum(layer.storage_bytes(self.capacity) for layer in self._layers)

    @property
    def live_tensor_bytes(self) -> int:
        return sum(layer.storage_bytes(self.position) for layer in self._layers)
