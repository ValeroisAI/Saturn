"""Small causal models for comparing recurrent mixing with full attention."""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import MAX_CONTEXT
from .associative import (
    delta_decay_powers, delta_read_grouped, delta_read_packed, delta_scan, delta_scan_with_snapshots,
)
from .kv_cache import AttentionCache, LayerKV, window_attention


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    width: int = 64
    layers: int = 2
    heads: int = 4
    local_width: int = 4
    scan_chunk: int = 32
    max_context: int = MAX_CONTEXT
    address_width: int = 64
    value_width: int = 16
    write_gate: str = "sigmoid"
    write_gate_bias: float = -2.0
    write_gate_combine: str = "sum"
    local_mixer: str = "static"
    attention_window: int | None = None
    delta_half_life: float | None = None
    delta_decay: str = "tokens"
    delta_slow_half_life: float | None = None

    def __post_init__(self):
        if min(self.vocab_size, self.width, self.layers, self.heads) < 1:
            raise ValueError("model dimensions must be positive")
        if self.width % (2 * self.heads):
            raise ValueError("attention head width must be even")
        if self.local_width < 2 or not 1 <= self.scan_chunk <= 32:
            raise ValueError("local_width must be at least two and scan_chunk within 1..32")
        if not 1 <= self.max_context <= MAX_CONTEXT:
            raise ValueError(f"max_context must be within 1..{MAX_CONTEXT}")
        if min(self.address_width, self.value_width) < 1:
            raise ValueError("address_width and value_width must be positive")
        if self.write_gate not in ("sigmoid", "sparse"):
            raise ValueError("write_gate must be sigmoid or sparse")
        if self.write_gate_combine not in ("sum", "product"):
            raise ValueError("write_gate_combine must be sum or product")
        if self.local_mixer not in ("static", "gated"):
            raise ValueError("local_mixer must be static or gated")
        if self.attention_window is not None and (
            type(self.attention_window) is not int or not 1 <= self.attention_window <= self.max_context
        ):
            raise ValueError("attention_window must be an integer within the model context")
        if self.delta_half_life is not None and (
            not math.isfinite(self.delta_half_life) or self.delta_half_life < 1
        ):
            raise ValueError("delta_half_life must be finite and at least one")
        if self.delta_slow_half_life is not None:
            if (self.delta_half_life is None or not math.isfinite(self.delta_slow_half_life)
                    or self.delta_slow_half_life <= self.delta_half_life):
                raise ValueError("delta_slow_half_life requires a finite half-life greater than delta_half_life")
            if self.value_width < 2:
                raise ValueError("two delta half-lives require at least two value columns")
        if self.delta_decay not in ("tokens", "writes"):
            raise ValueError("delta_decay must be tokens or writes")
        if self.delta_decay == "writes" and self.delta_half_life is None:
            raise ValueError("write-based decay requires a delta half-life")
        if not math.isfinite(self.write_gate_bias) or abs(self.write_gate_bias) > torch.finfo(torch.float32).max:
            raise ValueError("write_gate_bias must be representable in FP32")


@dataclass(frozen=True)
class LayerState:
    memory: Tensor
    local: Tensor


@dataclass(frozen=True)
class StreamState:
    position: int
    layers: tuple[LayerState, ...]

    @property
    def tensor_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for layer in self.layers
            for tensor in (layer.memory, layer.local)
        )


def _affine_prefix(decay: Tensor, write: Tensor) -> Tensor:
    """Inclusive affine prefix from zero state, with linear work and log depth."""
    if write.size(1) == 1:
        return write
    pairs = write.size(1) // 2
    pair_end = 2 * pairs
    left_decay, right_decay = decay[:, :pair_end:2], decay[:, 1:pair_end:2]
    pair_write = right_decay * write[:, :pair_end:2] + write[:, 1:pair_end:2]
    odd_state = _affine_prefix(right_decay * left_decay, pair_write)
    even_state = write[:, 2:pair_end:2] + decay[:, 2:pair_end:2] * odd_state[:, :-1]
    even_state = torch.cat((write[:, :1], even_state), dim=1)
    states = torch.stack((even_state, odd_state), dim=2).flatten(1, 2)
    if pair_end < write.size(1):
        tail = write[:, -1:] + decay[:, -1:] * odd_state[:, -1:]
        states = torch.cat((states, tail), dim=1)
    return states


def _scan(decay: Tensor, write: Tensor, initial: Tensor, chunk: int) -> Tensor:
    """Vectorize local prefixes and scan block transitions without full-context division."""
    steps = write.size(1)
    if steps == 1:
        return write + decay * initial[:, None]

    chunk = min(chunk, steps)
    padding = (-steps) % chunk
    if padding:
        decay = F.pad(decay, (0, 0, 0, padding), value=1)
        write = F.pad(write, (0, 0, 0, padding))
    decay = decay.unflatten(1, (-1, chunk))
    write = write.unflatten(1, (-1, chunk))
    local_decay = decay.cumprod(dim=2)
    local_state = (write / local_decay).cumsum(dim=2) * local_decay

    block_decay = local_decay[:, :, -1]
    block_write = local_state[:, :, -1]
    first_state = block_write[:, :1] + block_decay[:, :1] * initial[:, None]
    block_write = torch.cat((first_state, block_write[:, 1:]), dim=1)
    block_state = _affine_prefix(block_decay, block_write)
    incoming = torch.cat((initial[:, None], block_state[:, :-1]), dim=1)
    return (local_state + local_decay * incoming[:, :, None]).flatten(1, 2)[:, :steps]


class ReflexMixer(nn.Module):
    """Input-dependent diagonal memory plus a causal depthwise convolution."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input = nn.Linear(config.width, 3 * config.width)
        self.local = nn.Conv1d(config.width, config.width, config.local_width, groups=config.width)
        self.output = nn.Linear(config.width, config.width)
        self.scan_chunk = config.scan_chunk
        # Channels start with half-lives spread from 2 to 1,024 tokens.
        half_life = torch.logspace(math.log10(2), math.log10(1024), config.width)
        retention = 2 * torch.exp(-math.log(2) / half_life) - 1
        self.retention_bias = nn.Parameter(torch.logit(retention))

    def forward(self, x: Tensor, state: LayerState | None) -> tuple[Tensor, LayerState]:
        value, scale, read = self.input(x).chunk(3, dim=-1)
        scan_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        decay = 0.5 + 0.5 * torch.sigmoid(scale.to(scan_dtype) + self.retention_bias.to(scan_dtype))
        write = (1 - decay) * value.to(scan_dtype)
        value_channels = value.transpose(1, 2)
        saved_steps = self.local.kernel_size[0] - 1
        if state is None:
            memory = torch.zeros_like(write[:, 0])
            previous = value_channels.new_zeros(value.size(0), value.size(2), saved_steps)
        else:
            memory, previous = state.memory, state.local
        sequence = torch.cat((previous, value_channels), dim=2)
        local = _local_mix(self.local, sequence, x.size(1))
        history = _scan(decay, write, memory, self.scan_chunk)
        mixed = local + history.to(local.dtype) * torch.sigmoid(read)
        # Independent backing storage keeps the stream state small between chunks.
        next_state = LayerState(history[:, -1].clone(), sequence[:, :, -saved_steps:].clone())
        return self.output(mixed), next_state


def _local_mix(conv: nn.Conv1d, sequence: Tensor, steps: int) -> Tensor:
    if steps == 1 and sequence.device.type == "cpu" and sequence.dtype in (torch.float32, torch.float64):
        # A single output is one dot product per channel, avoiding CPU conv dispatch.
        return ((sequence * conv.weight[:, 0]).sum(dim=-1) + conv.bias)[:, None]
    return conv(sequence).transpose(1, 2)


def _gated_local_mix(
    conv: nn.Conv1d, sequence: Tensor, x: Tensor, gate_weight: Tensor, gate_bias: Tensor,
) -> Tensor:
    steps = x.size(1)
    far_width = conv.kernel_size[0] // 2
    near_width = conv.kernel_size[0] - far_width
    cpu_direct = sequence.device.type == "cpu" and sequence.dtype in (torch.float32, torch.float64)
    if cpu_direct and conv.kernel_size[0] == 4:
        history = sequence.transpose(1, 2)
        first, second, third, fourth = conv.weight[:, 0].unbind(1)
        far = torch.addcmul(history[:, :steps] * first, history[:, 1:steps + 1], second)
        near = torch.addcmul(history[:, 2:steps + 2] * third, history[:, 3:], fourth)
    elif cpu_direct and steps == 1:
        far_weight, near_weight = conv.weight[:, 0].split((far_width, near_width), dim=1)
        far = (sequence[:, :, :far_width] * far_weight).sum(dim=-1)[:, None]
        near = (sequence[:, :, -near_width:] * near_weight).sum(dim=-1)[:, None]
    else:
        if far_width == near_width:
            kernels = conv.weight.reshape(-1, 1, near_width)
        else:
            far_weight, near_weight = conv.weight[:, 0].split((far_width, near_width), dim=1)
            kernels = torch.stack((F.pad(far_weight, (0, 1)), near_weight), dim=1)
            kernels = kernels.reshape(-1, 1, near_width)
        bands = F.conv1d(sequence, kernels, groups=conv.groups).unflatten(1, (conv.groups, 2))
        far = bands[:, :, 0, :steps].transpose(1, 2)
        near = bands[:, :, 1, far_width:].transpose(1, 2)
    gate = torch.addcmul(gate_bias, x, gate_weight).sigmoid().to(near.dtype)
    # A zero gate logit recovers the sum of the original taps.
    return 2 * torch.lerp(far, near, gate) + conv.bias.to(near.dtype)


class TokenMemoryMixer(nn.Module):
    """Share token-local address, value, and write-gate features across readers."""

    def __init__(self, config: ModelConfig, *, attention: bool):
        super().__init__()
        self.attention = attention
        self.attention_window = config.attention_window
        fast, slow = config.delta_half_life, config.delta_slow_half_life
        self.delta_half_life = (fast, slow) if fast is not None and slow is not None else fast
        self.decay_on_write = config.delta_decay == "writes"
        self.chunk = config.scan_chunk
        self.sparse_gate = config.write_gate == "sparse" and not attention
        self.product_gate = config.write_gate_combine == "product"
        self.address = nn.Linear(config.width, config.address_width, bias=False)
        self.value = nn.Linear(config.width, config.value_width, bias=False)
        self.write_token = nn.Linear(config.width, 1)
        self.write_context = nn.Linear(config.width, 1, bias=False)
        nn.init.zeros_(self.write_token.weight)
        initial_bias = config.write_gate_bias
        if self.product_gate:
            rate = torch.tensor(initial_bias, dtype=torch.float64).sigmoid()
            if self.sparse_gate:
                rate = (1.2 * rate - 0.1).clamp(0, 1)
            factor = rate.sqrt()
            if self.sparse_gate:
                factor = (factor + 0.1) / 1.2
            # Two identical initial factors reproduce the combined reference rate.
            initial_bias = 2 * torch.logit(factor, eps=1e-6).item()
        nn.init.constant_(self.write_token.bias, initial_bias)
        nn.init.zeros_(self.write_context.weight)
        self.local = nn.Conv1d(config.width, config.width, config.local_width, groups=config.width)
        self.local_gate_weight = nn.Parameter(torch.zeros(config.width)) if config.local_mixer == "gated" else None
        self.local_gate_bias = nn.Parameter(torch.zeros(config.width)) if config.local_mixer == "gated" else None
        self.output = nn.Linear(config.value_width, config.width)
        if attention:
            self.recency = nn.Parameter(torch.tensor(0.0))

    def _history(self, x: Tensor, past: Tensor | None) -> Tensor:
        past_steps = max(2, self.local.kernel_size[0] - 1)
        if past is None:
            past = x.new_zeros(x.size(0), x.size(2), past_steps)
        return torch.cat((past.transpose(1, 2), x), dim=1)

    def _gate(self, current: Tensor, two_back: Tensor) -> Tensor:
        context = self.write_context(two_back)
        if self.product_gate:
            half_bias = self.write_token.bias * 0.5
            content = F.linear(current, self.write_token.weight, half_bias)
            return torch.cat((content, context + half_bias), dim=-1)
        return (self.write_token(current) + context).squeeze(-1)

    def _rates(self, logits: Tensor) -> Tensor:
        probabilities = logits.sigmoid()
        if self.sparse_gate:
            probabilities = (1.2 * probabilities - 0.1).clamp(0, 1)
        if self.product_gate:
            return probabilities.prod(dim=-1)
        return probabilities

    def write_probabilities(self, x: Tensor) -> Tensor:
        """Inspect effective write rates for a prefix, independently of supervision."""
        steps = x.size(1)
        return self._rates(self._gate(x, self._history(x, None)[:, -(steps + 2):-2]))

    def _attention_inputs(
        self, q: Tensor, k: Tensor, values: Tensor, gate: Tensor, position: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        # Bound the learned position bias so unseen lengths do not drown out content scores.
        steps = k.size(1)
        position_dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
        positions = torch.arange(position, position + steps, device=k.device, dtype=position_dtype)
        positions = (positions / 256).tanh().to(k.dtype)
        log_gate = F.logsigmoid(gate)
        if self.product_gate:
            log_gate = log_gate.sum(dim=-1)
        bias = (log_gate + self.recency * positions) / 12.0
        keys = torch.cat((k, bias.unsqueeze(-1)), dim=-1)
        queries = F.pad(q, (0, 1), value=1)
        value_width = values.size(-1)
        common_width = max(keys.size(-1), value_width)
        if common_width > keys.size(-1):
            padding = (0, common_width - keys.size(-1))
            keys, queries = F.pad(keys, padding), F.pad(queries, padding)
        values = F.pad(values, (0, common_width - value_width))
        return queries.unsqueeze(1), keys.unsqueeze(1), values.unsqueeze(1)

    def _features(self, x: Tensor, past: Tensor | None) -> tuple[Tensor, ...]:
        steps = x.size(1)
        history = self._history(x, past)
        projected = self.project_addresses(history[:, -(steps + 1):])
        keys, queries = projected[:, :-1], projected[:, 1:]
        payload = self.value(x)
        gate = self._gate(x, history[:, -(steps + 2):-2])
        local_steps = steps + self.local.kernel_size[0] - 1
        sequence = history[:, -local_steps:].transpose(1, 2)
        if self.local_gate_weight is None:
            local = _local_mix(self.local, sequence, steps)
        else:
            local = _gated_local_mix(self.local, sequence, x, self.local_gate_weight, self.local_gate_bias)
        tail = history[:, -(history.size(1) - steps):].transpose(1, 2)
        return keys, queries, payload, gate, local, tail

    def project_addresses(self, x: Tensor) -> Tensor:
        return F.normalize(self.address(x), dim=-1, eps=1e-6)

    def forward_cached(self, x: Tensor, cache: LayerKV, position: int) -> tuple[Tensor, Tensor]:
        keys, queries, values, gate, local, tail = self._features(x, cache.history)
        q, k, v = self._attention_inputs(queries, keys, values, gate, position)
        reads = cache.attend(q, k, v, position, scale=12.0, value_width=values.size(-1))
        reads = reads.squeeze(1)[..., :values.size(-1)]
        return local + self.output(reads), tail.clone(memory_format=torch.contiguous_format)

    def forward(self, x: Tensor, state: LayerState | None) -> tuple[Tensor, LayerState | None]:
        keys, queries, payload, gate, local, tail = self._features(x, None if state is None else state.local)
        if self.attention:
            q, k, v = self._attention_inputs(queries, keys, payload, gate, 0)
            if self.attention_window is None:
                reads = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=12.0)
            else:
                reads = window_attention(q, k, v, self.attention_window, scale=12.0)
            return local + self.output(reads.squeeze(1)[..., :payload.size(-1)]), None

        inputs = self._delta_inputs(keys, queries, payload, gate, state)
        output, memory = self._update_memory(*inputs)
        output = local + self.output(output.to(local.dtype))
        return output, LayerState(memory, tail.clone(memory_format=torch.contiguous_format))

    def forward_with_snapshots(
        self, x: Tensor, positions: tuple[int, ...],
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        keys, queries, payload, gate, local, _ = self._features(x, None)
        inputs = self._delta_inputs(keys, queries, payload, gate, None)
        reads, snapshots = delta_scan_with_snapshots(
            *inputs, self.chunk, positions, half_life=self.delta_half_life, decay_on_write=self.decay_on_write,
        )
        return local + self.output(reads.to(local.dtype)), snapshots

    def _delta_inputs(
        self, keys: Tensor, queries: Tensor, values: Tensor, gate: Tensor, state: LayerState | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        keys, queries, values = keys.to(dtype), queries.to(dtype), values.to(dtype)
        rates = self._rates(gate.to(dtype))
        memory = (keys.new_zeros(keys.size(0), keys.size(-1), values.size(-1))
                  if state is None else state.memory)
        return memory, keys, values, queries, rates

    def _update_memory(
        self, memory: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.sparse_gate and rates.device.type == "cpu" and not torch.is_grad_enabled():
            idle_retains_state = self.delta_half_life is None or self.decay_on_write
            if not rates.any():
                reads = queries @ memory
                if idle_retains_state:
                    return reads, memory
                powers = delta_decay_powers(rates, self.delta_half_life, False, values.size(-1))
                return reads * powers, memory * powers[:, -1, None]
            if idle_retains_state and rates.size(0) == 1 and rates.size(1) >= self.chunk:
                positions = rates[0].nonzero().flatten()
                active, steps = positions.numel(), rates.size(1)
                if active <= min(self.chunk, steps // 2):
                    return delta_read_packed(memory, keys, values, queries, rates, positions,
                                             write_half_life=self.delta_half_life)
                # Dense BLAS wins at higher write densities on the CPU.
                if active <= 3 * steps // 8:
                    return delta_read_grouped(memory, keys, values, queries, rates, positions, self.chunk,
                                              write_half_life=self.delta_half_life)
            if self.decay_on_write and rates.numel() == 1:
                # The preceding idle check established that this token writes.
                return delta_scan(memory, keys, values, queries, rates, self.chunk,
                                  half_life=self.delta_half_life)
        return delta_scan(memory, keys, values, queries, rates, self.chunk,
                          half_life=self.delta_half_life, decay_on_write=self.decay_on_write)


class AttentionMixer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)
        self.heads = config.heads
        self.attention_window = config.attention_window
        head_width = config.width // config.heads
        freq = 10000 ** (-torch.arange(0, head_width, 2, dtype=torch.float32) / head_width)
        self.register_buffer("frequency", freq, persistent=False)

    def _project(self, x: Tensor, position: int) -> tuple[Tensor, Tensor, Tensor]:
        batch, steps, _ = x.shape
        q, k, v = self.input(x).reshape(batch, steps, 3, self.heads, -1).unbind(dim=2)
        angle = torch.arange(position, position + steps, device=x.device)[:, None] * self.frequency.float()
        cos, sin = angle.cos(), angle.sin()
        q, k = (_rotate(t, cos, sin).transpose(1, 2) for t in (q, k))
        return q, k, v.transpose(1, 2)

    def _out(self, mixed: Tensor, x: Tensor) -> Tensor:
        return self.output(mixed.transpose(1, 2).reshape_as(x))

    def forward(self, x: Tensor, state: None) -> tuple[Tensor, None]:
        q, k, v = self._project(x, 0)
        if self.attention_window is None:
            reads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            reads = window_attention(q, k, v, self.attention_window)
        return self._out(reads, x), None

    def forward_cached(self, x: Tensor, cache: LayerKV, position: int) -> tuple[Tensor, None]:
        q, k, v = self._project(x, position)
        return self._out(cache.attend(q, k, v, position), x), None


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    cos, sin = cos[None, :, None].to(x.dtype), sin[None, :, None].to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, config: ModelConfig, mixer: nn.Module):
        super().__init__()
        self.mixer = mixer
        self.mix_norm = nn.LayerNorm(config.width)
        self.ff_norm = nn.LayerNorm(config.width)
        self.ff = nn.Sequential(
            nn.Linear(config.width, 4 * config.width), nn.GELU(),
            nn.Linear(4 * config.width, config.width),
        )

    def forward(
        self, x: Tensor, state: LayerState | None, *, last_only: bool = False,
    ) -> tuple[Tensor, LayerState | None]:
        mixed, next_state = self.mixer(self.mix_norm(x), state)
        return self._residual(x, mixed, last_only=last_only), next_state

    def forward_with_snapshots(
        self, x: Tensor, positions: tuple[int, ...],
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        mixed, snapshots = self.mixer.forward_with_snapshots(self.mix_norm(x), positions)
        return self._residual(x, mixed), snapshots

    def forward_cached(
        self, x: Tensor, cache: LayerKV, position: int, *, last_only: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        mixed, history = self.mixer.forward_cached(self.mix_norm(x), cache, position)
        return self._residual(x, mixed, last_only=last_only), history

    def _residual(self, x: Tensor, mixed: Tensor, *, last_only: bool = False) -> Tensor:
        if last_only and x.size(1) > 1:
            x, mixed = x[:, -1:], mixed[:, -1:]
        x = x + mixed
        return x + self.ff(self.ff_norm(x))


class CausalLM(nn.Module):
    """Shared decoder and tied token embeddings for the mixer comparison."""

    def __init__(self, config: ModelConfig, architecture: str):
        super().__init__()
        mixers = {
            "reflex": ReflexMixer, "attention": AttentionMixer,
            "delta": lambda config: TokenMemoryMixer(config, attention=False),
            "memory_attention": lambda config: TokenMemoryMixer(config, attention=True),
        }
        if config.local_mixer == "gated" and architecture not in ("delta", "memory_attention"):
            raise ValueError("the gated local mixer requires delta or memory_attention")
        if config.attention_window is not None and architecture not in ("attention", "memory_attention"):
            raise ValueError("attention_window requires attention or memory_attention")
        if config.delta_half_life is not None and architecture != "delta":
            raise ValueError("delta_half_life requires the delta architecture")
        self.config = config
        self.architecture = architecture
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(
            Block(config, mixers[architecture](config)) for _ in range(config.layers)
        )
        self.output_norm = nn.LayerNorm(config.width)

    def forward(self, tokens: Tensor) -> Tensor:
        return self._run(tokens, None)[0]

    def forward_with_memory_snapshots(
        self, tokens: Tensor, positions: tuple[int, ...],
    ) -> tuple[Tensor, tuple[tuple[Tensor, ...], ...]]:
        """Return logits and delta memory matrices at each position, grouped by layer."""
        if self.architecture != "delta":
            raise ValueError("memory snapshots require the delta architecture")
        self._window_end(tokens, 0)
        x = self.embedding(tokens)
        layers = []
        for block in self.blocks:
            x, snapshots = block.forward_with_snapshots(x, positions)
            layers.append(snapshots)
        return self._logits(x, False), tuple(layers)

    def stream(
        self, tokens: Tensor, state: StreamState | None = None, *, last_only: bool = False,
    ) -> tuple[Tensor, StreamState]:
        if self.architecture not in ("reflex", "delta"):
            raise ValueError("stream is available for the reflex and delta architectures")
        return self._run(tokens, state, last_only=last_only)

    def start_cache(self, capacity: int, *, compact_values: bool = False) -> AttentionCache:
        if self.architecture not in ("attention", "memory_attention"):
            raise ValueError("KV caching is available for attention architectures")
        if not 1 <= capacity <= self.config.max_context:
            raise ValueError(f"cache capacity must be within 1..{self.config.max_context:,}")
        if compact_values and self.architecture != "memory_attention":
            raise ValueError("compact values require the shared memory-feature attention model")
        return AttentionCache(self, capacity, len(self.blocks), compact_values=compact_values,
                              window=self.config.attention_window)

    @torch.inference_mode()
    def stream_cached(self, tokens: Tensor, cache: AttentionCache, *, last_only: bool = False) -> Tensor:
        """Append a chunk and return logits, reusing all previously projected keys and values."""
        if cache._owner is not self:
            raise ValueError("cache belongs to a different model")
        if tokens.ndim != 2 or not tokens.size(0) or not tokens.size(1):
            raise ValueError("tokens must be a nonempty [batch, time] tensor")
        end = cache.position + tokens.size(1)
        if end > cache.capacity:
            raise ValueError(f"stream exceeds its {cache.capacity:,}-token cache capacity")
        if cache._batch_size is not None and tokens.size(0) != cache._batch_size:
            raise ValueError("cache batch size changed; start a new cache")
        x = self.embedding(tokens)
        layers = cache._layers
        if self.config.attention_window is not None:
            # Stage replacement tails so a failed append leaves the previous windows intact.
            layers = tuple(replace(layer) for layer in layers)
        histories = []
        for index, (block, layer) in enumerate(zip(self.blocks, layers)):
            x, history = block.forward_cached(
                x, layer, cache.position, last_only=last_only and index + 1 == len(self.blocks),
            )
            histories.append(history)
        logits = self._logits(x, last_only)
        # Commit the local histories and cursor only after all layers succeed.
        for layer, history in zip(layers, histories):
            layer.history = history
        cache._layers = layers
        cache._position = end
        cache._batch_size = tokens.size(0)
        return logits

    def _logits(self, x: Tensor, last_only: bool) -> Tensor:
        if last_only:
            x = x[:, -1:]
        return F.linear(self.output_norm(x), self.embedding.weight)

    def _window_end(self, tokens: Tensor, position: int) -> int:
        if tokens.ndim != 2 or tokens.size(1) == 0:
            raise ValueError("tokens must be a nonempty [batch, time] tensor")
        end = position + tokens.size(1)
        if not 0 <= position < end <= self.config.max_context:
            raise ValueError(f"stream exceeds its {self.config.max_context:,}-token context")
        return end

    def _run(
        self, tokens: Tensor, state: StreamState | None, *, last_only: bool = False,
    ) -> tuple[Tensor, StreamState]:
        end = self._window_end(tokens, state.position if state is not None else 0)
        if state is not None and len(state.layers) != len(self.blocks):
            raise ValueError("stream state layer count must match the model")
        x = self.embedding(tokens)
        layers = []
        for index, block in enumerate(self.blocks):
            previous = state.layers[index] if state is not None else None
            x, next_layer = block(x, previous, last_only=last_only and index + 1 == len(self.blocks))
            if next_layer is not None:
                layers.append(next_layer)
        return self._logits(x, last_only), StreamState(end, tuple(layers))
