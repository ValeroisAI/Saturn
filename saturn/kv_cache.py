"""Reserved KV storage for exact cached self-attention."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class LayerKV:
    capacity: int
    compact_values: bool = False
    keys: Tensor | None = None
    values: Tensor | None = None
    history: Tensor | None = None

    def attend(
        self, q: Tensor, k: Tensor, v: Tensor, position: int, *, scale: float | None = None,
        value_width: int | None = None,
    ) -> Tensor:
        end = position + k.size(2)
        stored_values = v[..., :value_width] if self.compact_values and value_width is not None else v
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

    def storage_bytes(self, length: int) -> int:
        tensors = () if self.keys is None else (self.keys[:, :, :length], self.values[:, :, :length])
        if self.history is not None:
            tensors += (self.history,)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class AttentionCache:
    """Append-only state for one batch and one model until the reserved capacity."""

    def __init__(
        self, owner: torch.nn.Module, capacity: int, layer_count: int, *, compact_values: bool,
    ):
        self._owner = owner
        self._capacity = capacity
        self._position = 0
        self._batch_size = None
        self._layers = tuple(LayerKV(capacity, compact_values=compact_values) for _ in range(layer_count))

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
