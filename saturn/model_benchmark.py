"""Measure batch-one generation or held-out byte prediction."""

import argparse
import json
import math
import pickle
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from . import MAX_CONTEXT
from .checkpoint import load_checkpoint
from .model import CausalLM, ModelConfig


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def score_text(
    model: CausalLM, text: torch.Tensor, length: int, chunk: int, *,
    compact_values: bool = False,
) -> dict:
    """Score the next actual byte at each position, carrying state across chunks."""
    if not 1 <= length <= model.config.max_context or chunk < 1:
        raise ValueError("score length must fit the context and chunk must be positive")
    device = model.embedding.weight.device
    cached = model.architecture in ("attention", "memory_attention")
    tokens = text[:, :length + 1].to(device)
    if tokens.size(1) <= length:
        raise ValueError("scoring requires one target byte after the last input position")
    state = model.start_cache(length, compact_values=compact_values) if cached else None
    total = torch.zeros((), device=device, dtype=torch.float64)
    _sync(device)
    start = time.perf_counter()
    for offset in range(0, length, chunk):
        end = min(offset + chunk, length)
        current = tokens[:, offset:end]
        if cached:
            logits = model.stream_cached(current, state)
        else:
            logits, state = model.stream(current, state)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        targets = tokens[:, offset + 1:end + 1]
        total.add_(F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum"))
    _sync(device)
    elapsed = time.perf_counter() - start
    if state.position != length:
        raise RuntimeError("scoring stream did not reach the requested length")
    scored_tokens = tokens.size(0) * length
    return {
        "total_tokens": state.position,
        "chunk": min(chunk, length),
        "bits_per_byte": total.item() / (scored_tokens * math.log(2)),
        "score_seconds": elapsed,
        "score_tokens_per_second": scored_tokens / elapsed,
        "persistent_state_tensor_bytes": state.tensor_bytes,
        "live_state_tensor_bytes": state.live_tensor_bytes if cached else state.tensor_bytes,
    }


@torch.inference_mode()
def measure(
    model: CausalLM, length: int, chunk: int | None, decode_steps: int, seed: int,
    prompt: torch.Tensor | None = None, *, compact_values: bool = False, last_only: bool = False,
) -> dict:
    device = model.embedding.weight.device
    prefix = length - decode_steps
    config = model.config
    cached = model.architecture in ("attention", "memory_attention")
    chunk = chunk if chunk is not None else (prefix if cached and config.attention_window is None else 512)
    if prompt is None:
        rng = torch.Generator().manual_seed(seed)
        prompt = torch.randint(config.vocab_size, (1, prefix), generator=rng)
    prompt = prompt[:, :prefix].to(device)

    def advance(tokens, state):
        if cached:
            return model.stream_cached(tokens, state, last_only=last_only), state
        return model.stream(tokens, state, last_only=last_only)

    warmup = prompt[:, :min(chunk, prefix, 512)]
    warmup_state = model.start_cache(warmup.size(1) + 1, compact_values=compact_values) if cached else None
    warmup_logits, warmup_state = advance(warmup, warmup_state)
    advance(warmup_logits[:, -1:].argmax(dim=-1), warmup_state)
    del warmup_logits, warmup_state
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    state = model.start_cache(length, compact_values=compact_values) if cached else None
    for position in range(0, prefix, chunk):
        logits, state = advance(prompt[:, position:position + chunk], state)
    next_token = logits[:, -1:].argmax(dim=-1)
    del logits
    _sync(device)
    prefill_elapsed = time.perf_counter() - start
    prefill_state_bytes = state.tensor_bytes

    step_times = []
    for _ in range(decode_steps):
        start = time.perf_counter_ns()
        logits, state = advance(next_token, state)
        next_token = logits.argmax(dim=-1)
        _sync(device)
        step_times.append((time.perf_counter_ns() - start) / 1000)
    if state.position != length or (
        model.config.attention_window is None and state.tensor_bytes != prefill_state_bytes
    ):
        raise RuntimeError("stream state has inconsistent position or size")

    return {
        "total_tokens": state.position,
        "prefill_tokens": prefix,
        "prefill_chunk": min(chunk, prefix),
        "prefill_seconds": prefill_elapsed,
        "prefill_tokens_per_second": prefix / prefill_elapsed,
        "decode_tokens": decode_steps,
        "decode_median_us": statistics.median(step_times),
        "decode_p95_us": sorted(step_times)[math.ceil(0.95 * decode_steps) - 1],
        "persistent_state_tensor_bytes": state.tensor_bytes,
        "live_state_tensor_bytes": state.live_tensor_bytes if cached else state.tensor_bytes,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--chunk", type=int, help="Chunk size, defaults to 512 or one full-attention prefill call")
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--architecture", choices=("reflex", "delta", "attention", "memory_attention"))
    parser.add_argument("--checkpoint", type=Path, help="Use a matching trained model and its saved config")
    parser.add_argument("--input-text", type=Path, help="Use the first bytes as a fixed prompt")
    parser.add_argument("--teacher-forced", action="store_true",
                        help="Score actual next bytes throughout input-text instead of generating")
    parser.add_argument("--compact-values", action="store_true", help="Omit SDPA value padding from the KV cache")
    parser.add_argument("--last-logit-only", action="store_true",
                        help="Only project the final token of each prefill chunk for generation")
    parser.add_argument("--address-width", type=int, default=64)
    parser.add_argument("--value-width", type=int, default=16)
    parser.add_argument("--scan-chunk", type=int, default=32)
    parser.add_argument("--write-gate", choices=("sigmoid", "sparse"))
    parser.add_argument("--write-gate-combine", choices=("sum", "product"))
    parser.add_argument("--attention-window", type=int)
    parser.add_argument("--delta-half-life", type=float, help="Set the half-life of the delta matrix or its fast columns")
    parser.add_argument("--delta-slow-half-life", type=float, help="Set the longer half-life of the remaining columns")
    parser.add_argument("--delta-decay", choices=("tokens", "writes"), help="Override which positions cause delta decay")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.decode_steps, args.threads) < 1 or (args.chunk is not None and args.chunk < 1):
        parser.error("chunk, decode-steps and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.teacher_forced and (not args.input_text or args.last_logit_only):
        parser.error("teacher-forced requires input-text and per-token logits")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    try:
        if args.checkpoint:
            model = load_checkpoint(args.checkpoint, args.device)
            if args.architecture is not None and args.architecture != model.architecture:
                parser.error("architecture does not match the checkpoint")
            if args.write_gate is not None and args.write_gate != model.config.write_gate:
                parser.error("write-gate does not match the checkpoint")
            if args.write_gate_combine is not None and args.write_gate_combine != model.config.write_gate_combine:
                parser.error("write-gate-combine does not match the checkpoint")
            if args.attention_window is not None and args.attention_window != model.config.attention_window:
                parser.error("attention-window does not match the checkpoint")
            overrides = {
                name: getattr(args, name) for name in ("delta_half_life", "delta_slow_half_life", "delta_decay")
                if getattr(args, name) is not None
            }
            config = replace(model.config, **overrides)
            if config != model.config:
                adapted = CausalLM(config, model.architecture).to(args.device, dtype=model.embedding.weight.dtype)
                adapted.load_state_dict(model.state_dict())
                model = adapted.eval()
        else:
            architecture = args.architecture or "reflex"
            gate = args.write_gate or "sigmoid"
            if gate != "sigmoid" and architecture != "delta":
                parser.error("the sparse write gate requires the delta architecture")
            combine = args.write_gate_combine or "sum"
            if combine == "product" and architecture not in ("delta", "memory_attention"):
                parser.error("a product write gate requires delta or memory_attention")
            config = ModelConfig(
                256, args.width, args.layers, args.heads, scan_chunk=args.scan_chunk,
                address_width=args.address_width, value_width=args.value_width, write_gate=gate,
                write_gate_combine=combine, attention_window=args.attention_window,
                delta_half_life=args.delta_half_life, delta_decay=args.delta_decay or "tokens",
                delta_slow_half_life=args.delta_slow_half_life,
            )
            model = CausalLM(config, architecture).to(args.device).eval()
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    args.architecture, args.write_gate = model.architecture, model.config.write_gate
    args.write_gate_combine = model.config.write_gate_combine
    args.attention_window = model.config.attention_window
    args.delta_half_life = model.config.delta_half_life
    args.delta_slow_half_life = model.config.delta_slow_half_life
    args.delta_decay = model.config.delta_decay
    cached = model.architecture in ("attention", "memory_attention")
    if args.compact_values and model.architecture != "memory_attention":
        parser.error("compact-values requires memory_attention")
    minimum = 1 if args.teacher_forced else args.decode_steps + 1
    if args.lengths is None:
        defaults = [512, 4096, 16384] if cached and args.attention_window is None else [4096, 256000, MAX_CONTEXT]
        args.lengths = [length for length in defaults if minimum <= length <= model.config.max_context]
    if not args.lengths or any(not minimum <= length <= model.config.max_context for length in args.lengths):
        parser.error(f"lengths must be within {minimum}..{model.config.max_context}")
    prompt = None
    if args.input_text:
        if model.config.vocab_size != 256:
            parser.error("input-text requires a 256-token byte vocabulary")
        try:
            content = bytearray(args.input_text.read_bytes().replace(b"\r\n", b"\n"))
        except OSError as error:
            parser.error(str(error))
        required = max(args.lengths) + (1 if args.teacher_forced else -args.decode_steps)
        if len(content) < required:
            parser.error(f"input-text needs at least {required:,} bytes")
        prompt = torch.frombuffer(content, dtype=torch.uint8).long().unsqueeze(0)
    if args.teacher_forced:
        results = [score_text(model, prompt, length, args.chunk or 512, compact_values=args.compact_values)
                   for length in args.lengths]
    else:
        results = [measure(model, length, args.chunk, args.decode_steps, args.seed, prompt,
                           compact_values=args.compact_values, last_only=args.last_logit_only)
                   for length in args.lengths]
    output = {
        "torch": str(torch.__version__),
        "config": vars(args),
        "model_config": asdict(model.config),
        "dtype": str(model.embedding.weight.dtype),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "results": results,
    }
    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()
