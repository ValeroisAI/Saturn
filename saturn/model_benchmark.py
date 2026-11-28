"""Measure batch-one recurrent model prefill and greedy decoding on streamed tokens."""

import argparse
import json
import math
import statistics
import time

import torch

from . import MAX_CONTEXT
from .model import CausalLM, ModelConfig


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure(model: CausalLM, length: int, chunk: int, decode_steps: int, seed: int) -> dict:
    device = model.embedding.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    prefix = length - decode_steps
    config = model.config
    warmup = torch.randint(config.vocab_size, (1, min(chunk, prefix)), device=device, generator=rng)
    warmup_logits, warmup_state = model.stream(warmup)
    model.stream(warmup_logits[:, -1:].argmax(dim=-1), warmup_state)
    del warmup_logits, warmup_state, warmup
    rng.manual_seed(seed)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    state = None
    start = time.perf_counter()
    for position in range(0, prefix, chunk):
        size = min(prefix - position, chunk)
        tokens = torch.randint(config.vocab_size, (1, size), device=device, generator=rng)
        logits, state = model.stream(tokens, state)
    next_token = logits[:, -1:].argmax(dim=-1)
    del logits
    _sync(device)
    prefill_elapsed = time.perf_counter() - start
    prefill_state_bytes = state.tensor_bytes

    step_times = []
    for _ in range(decode_steps):
        start = time.perf_counter_ns()
        logits, state = model.stream(next_token, state)
        next_token = logits.argmax(dim=-1)
        _sync(device)
        step_times.append((time.perf_counter_ns() - start) / 1000)
    if state.position != length or state.tensor_bytes != prefill_state_bytes:
        raise RuntimeError("stream state has inconsistent position or size")

    return {
        "total_tokens": state.position,
        "prefill_tokens": prefix,
        "prefill_seconds": prefill_elapsed,
        "prefill_tokens_per_second": prefix / prefill_elapsed,
        "decode_tokens": decode_steps,
        "decode_median_us": statistics.median(step_times),
        "decode_p95_us": sorted(step_times)[math.ceil(0.95 * decode_steps) - 1],
        "persistent_state_tensor_bytes": state.tensor_bytes,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 256000, MAX_CONTEXT])
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--architecture", choices=("reflex", "delta"), default="reflex")
    parser.add_argument("--address-width", type=int, default=64)
    parser.add_argument("--value-width", type=int, default=16)
    parser.add_argument("--scan-chunk", type=int, default=32)
    parser.add_argument("--write-gate", choices=("sigmoid", "sparse"), default="sigmoid")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.chunk, args.decode_steps, args.threads) < 1:
        parser.error("chunk, decode-steps and threads must be positive")
    if any(not args.decode_steps < length <= MAX_CONTEXT for length in args.lengths):
        parser.error("lengths must exceed decode-steps and respect the model context limit")
    if args.write_gate != "sigmoid" and args.architecture != "delta":
        parser.error("the sparse write gate requires the delta architecture")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    try:
        config = ModelConfig(
            256, args.width, args.layers, args.heads, scan_chunk=args.scan_chunk,
            address_width=args.address_width, value_width=args.value_width, write_gate=args.write_gate,
        )
    except ValueError as error:
        parser.error(str(error))
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = CausalLM(config, args.architecture).to(args.device).eval()
    output = {
        "torch": str(torch.__version__),
        "config": vars(args),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "results": [measure(model, length, args.chunk, args.decode_steps, args.seed)
                    for length in args.lengths],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
