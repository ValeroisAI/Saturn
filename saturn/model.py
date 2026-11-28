"""Small causal models for comparing recurrent mixing with full attention."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import MAX_CONTEXT
from .associative import delta_read_packed, delta_read_write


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


class TokenMemoryMixer(nn.Module):
    """Share token-local address, value, and write-gate features across readers."""

    def __init__(self, config: ModelConfig, *, attention: bool):
        super().__init__()
        self.attention = attention
        self.chunk = config.scan_chunk
        self.sparse_gate = config.write_gate == "sparse" and not attention
        self.address = nn.Linear(config.width, config.address_width, bias=False)
        self.value = nn.Linear(config.width, config.value_width, bias=False)
        self.write_token = nn.Linear(config.width, 1)
        self.write_context = nn.Linear(config.width, 1, bias=False)
        nn.init.zeros_(self.write_token.weight)
        nn.init.constant_(self.write_token.bias, -2.0)
        nn.init.zeros_(self.write_context.weight)
        self.local = nn.Conv1d(config.width, config.width, config.local_width, groups=config.width)
        self.output = nn.Linear(config.value_width, config.width)
        if attention:
            self.recency = nn.Parameter(torch.tensor(0.0))

    def _history(self, x: Tensor, state: LayerState | None) -> Tensor:
        past_steps = max(2, self.local.kernel_size[0] - 1)
        past = x.new_zeros(x.size(0), x.size(2), past_steps) if state is None else state.local
        return torch.cat((past.transpose(1, 2), x), dim=1)

    def _gate(self, current: Tensor, two_back: Tensor) -> Tensor:
        return (self.write_token(current) + self.write_context(two_back)).squeeze(-1)

    def _rates(self, logits: Tensor) -> Tensor:
        probabilities = logits.sigmoid()
        if self.sparse_gate:
            return (1.2 * probabilities - 0.1).clamp(0, 1)
        return probabilities

    def write_probabilities(self, x: Tensor) -> Tensor:
        """Inspect effective write rates for a prefix, independently of supervision."""
        steps = x.size(1)
        return self._rates(self._gate(x, self._history(x, None)[:, -(steps + 2):-2]))

    def _attention(self, q: Tensor, k: Tensor, values: Tensor, gate: Tensor) -> Tensor:
        # Bound the learned position bias so unseen lengths do not drown out content scores.
        steps = k.size(1)
        positions = (torch.arange(steps, dtype=k.dtype, device=k.device) / 256).tanh()
        bias = (F.logsigmoid(gate) + self.recency * positions) / 12.0
        keys = torch.cat((k, bias.unsqueeze(-1)), dim=-1)
        queries = F.pad(q, (0, 1), value=1)
        value_width = values.size(-1)
        common_width = max(keys.size(-1), value_width)
        if common_width > keys.size(-1):
            padding = (0, common_width - keys.size(-1))
            keys, queries = F.pad(keys, padding), F.pad(queries, padding)
        values = F.pad(values, (0, common_width - value_width))
        reads = F.scaled_dot_product_attention(
            queries.unsqueeze(1), keys.unsqueeze(1), values.unsqueeze(1), is_causal=True, scale=12.0,
        )
        return reads.squeeze(1)[..., :value_width]

    def forward(self, x: Tensor, state: LayerState | None) -> tuple[Tensor, LayerState | None]:
        steps = x.size(1)
        history = self._history(x, state)
        projected = F.normalize(self.address(history[:, -(steps + 1):]), dim=-1, eps=1e-6)
        keys, queries = projected[:, :-1], projected[:, 1:]
        payload = self.value(x)
        gate = self._gate(x, history[:, -(steps + 2):-2])
        local_steps = steps + self.local.kernel_size[0] - 1
        local = _local_mix(self.local, history[:, -local_steps:].transpose(1, 2), steps)
        if self.attention:
            return local + self.output(self._attention(queries, keys, payload, gate)), None

        dtype = torch.float64 if payload.dtype == torch.float64 else torch.float32
        keys, queries, payload = keys.to(dtype), queries.to(dtype), payload.to(dtype)
        rates = self._rates(gate.to(dtype))
        memory = (keys.new_zeros(x.size(0), keys.size(-1), payload.size(-1))
                  if state is None else state.memory)
        output, memory = self._update_memory(memory, keys, payload, queries, rates)
        output = local + self.output(output.to(local.dtype))
        past_steps = history.size(1) - steps
        tail = history[:, -past_steps:].transpose(1, 2).clone(memory_format=torch.contiguous_format)
        return output, LayerState(memory, tail)

    def _update_memory(
        self, memory: Tensor, keys: Tensor, values: Tensor, queries: Tensor, rates: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.sparse_gate and rates.device.type == "cpu" and not torch.is_grad_enabled():
            if not rates.any():
                return queries @ memory, memory
            if rates.size(0) == 1 and rates.size(1) >= self.chunk:
                positions = rates[0].nonzero().flatten()
                if positions.numel() <= min(self.chunk, rates.size(1) // 2):
                    return delta_read_packed(memory, keys, values, queries, rates, positions)
        reads = []
        for offset in range(0, keys.size(1), self.chunk):
            block = slice(offset, offset + self.chunk)
            read, memory = delta_read_write(
                memory, keys[:, block], values[:, block], queries[:, block], rates[:, block],
            )
            reads.append(read)
        return torch.cat(reads, dim=1), memory


class AttentionMixer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)
        self.heads = config.heads
        head_width = config.width // config.heads
        freq = 10000 ** (-torch.arange(0, head_width, 2, dtype=torch.float32) / head_width)
        self.register_buffer("frequency", freq, persistent=False)

    def forward(self, x: Tensor, state: None) -> tuple[Tensor, None]:
        batch, steps, width = x.shape
        q, k, v = self.input(x).reshape(batch, steps, 3, self.heads, -1).unbind(dim=2)
        angle = torch.arange(steps, device=x.device)[:, None] * self.frequency.float()
        cos, sin = angle.cos(), angle.sin()
        q, k = (_rotate(t, cos, sin).transpose(1, 2) for t in (q, k))
        mixed = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=True)
        return self.output(mixed.transpose(1, 2).reshape(batch, steps, width)), None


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

    def forward(self, x: Tensor, state: LayerState | None) -> tuple[Tensor, LayerState | None]:
        mixed, next_state = self.mixer(self.mix_norm(x), state)
        x = x + mixed
        return x + self.ff(self.ff_norm(x)), next_state


class CausalLM(nn.Module):
    """Shared decoder and tied token embeddings for the mixer comparison."""

    def __init__(self, config: ModelConfig, architecture: str):
        super().__init__()
        mixers = {
            "reflex": ReflexMixer, "attention": AttentionMixer,
            "delta": lambda config: TokenMemoryMixer(config, attention=False),
            "memory_attention": lambda config: TokenMemoryMixer(config, attention=True),
        }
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

    def stream(self, tokens: Tensor, state: StreamState | None = None) -> tuple[Tensor, StreamState]:
        if self.architecture not in ("reflex", "delta"):
            raise ValueError("stream is available for the reflex and delta architectures")
        return self._run(tokens, state)

    def _run(self, tokens: Tensor, state: StreamState | None) -> tuple[Tensor, StreamState]:
        if tokens.ndim != 2 or tokens.size(1) == 0:
            raise ValueError("tokens must be a nonempty [batch, time] tensor")
        position = state.position if state is not None else 0
        end = position + tokens.size(1)
        if not 0 <= position < end <= self.config.max_context:
            raise ValueError(f"stream exceeds its {self.config.max_context:,}-token context")
        if state is not None and len(state.layers) != len(self.blocks):
            raise ValueError("stream state layer count must match the model")
        x = self.embedding(tokens)
        layers = []
        for index, block in enumerate(self.blocks):
            previous = state.layers[index] if state is not None else None
            x, next_layer = block(x, previous)
            if next_layer is not None:
                layers.append(next_layer)
        logits = F.linear(self.output_norm(x), self.embedding.weight)
        return logits, StreamState(end, tuple(layers))
