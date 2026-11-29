"""Train attention, sum memory, and delta memory on controlled key/value recall."""

import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from . import MAX_CONTEXT
from .associative import AssociativeRecall
from .episode import Episode, make_episode

_ARCHITECTURES = ("attention", "sum", "delta")


def _inputs(episode: Episode, device: torch.device) -> tuple:
    return tuple(tensor.to(device) for tensor in (episode.write_keys, episode.write_values, episode.query_keys))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(
    model: AssociativeRecall, bindings: int, rewrites: int, args,
    rng: torch.Generator, device: torch.device,
) -> dict:
    model.eval()
    counts = {"original": [0, 0], "rewritten": [0, 0]}
    cross_entropy = 0.0
    for _ in range(args.eval_batches):
        episode = make_episode(
            args.batch_size, bindings, rewrites, min(args.queries, bindings), rng,
            key_count=args.keys, value_count=args.values,
        )
        answers = episode.answers.to(device)
        logits = model(*_inputs(episode, device))
        cross_entropy += F.cross_entropy(logits.flatten(0, 1), answers.flatten(), reduction="sum").item()
        matches = logits.argmax(-1).eq(answers)
        rewritten = episode.answer_write_indices.to(device) >= bindings
        for label, mask in (("original", ~rewritten), ("rewritten", rewritten)):
            counts[label][0] += (matches & mask).sum().item()
            counts[label][1] += mask.sum().item()
    correct = sum(count[0] for count in counts.values())
    queries = sum(count[1] for count in counts.values())
    return {
        "bindings": bindings,
        "rewrite_events": rewrites,
        "loss": cross_entropy / queries,
        "correct": correct,
        "queries": queries,
        "by_last_write": {
            label: {"correct": count[0], "queries": count[1]} for label, count in counts.items()
        },
    }


@torch.inference_mode()
def evaluate_long_stream(
    model: AssociativeRecall, length: int, bindings: int, seed: int, device: torch.device,
) -> dict:
    """Protect early anchors from rewrites and query them once after a long stream."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    key_ids = torch.randperm(model.keys.num_embeddings, generator=rng)[:bindings]
    value_count = model.values.num_embeddings
    anchors = max(1, bindings // 4)
    answers = torch.randint(value_count, (bindings,), generator=rng)
    queries = key_ids.unsqueeze(0).to(device)
    state = model.write(queries, answers.unsqueeze(0).to(device))
    rewrites = length - 2 * bindings
    _sync(device)
    start = time.perf_counter()
    for offset in range(0, rewrites, 2048):
        size = min(2048, rewrites - offset)
        slots = torch.randint(anchors, bindings, (size,), generator=rng)
        values = torch.randint(value_count, (size,), generator=rng)
        latest = torch.full((bindings,), -1, dtype=torch.long)
        latest.scatter_reduce_(0, slots, torch.arange(size), reduce="amax")
        changed = latest >= 0
        answers[changed] = values[latest[changed]]
        state = model.write(
            key_ids[slots].unsqueeze(0).to(device), values.unsqueeze(0).to(device), state,
        )
    _sync(device)
    elapsed = time.perf_counter() - start
    matches = model.read(queries, state).argmax(-1).cpu()[0].eq(answers)
    return {
        "events": length,
        "initial_writes": bindings,
        "rewrite_events": rewrites,
        "state_tensor_bytes": state.numel() * state.element_size(),
        "rewrite_seconds": elapsed,
        "anchors": {"correct": matches[:anchors].sum().item(), "queries": anchors},
        "hot_region": {"correct": matches[anchors:].sum().item(), "queries": bindings - anchors},
    }


def train(architecture: str, seed: int, args, device: torch.device) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    model = AssociativeRecall(
        architecture, args.keys, args.values, args.width, args.write_chunk, args.value_width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for step in range(args.steps):
        if step == args.warmup:
            _sync(device)
            start = time.perf_counter()
        episode = make_episode(
            args.batch_size, args.bindings, args.rewrites, args.queries, rng,
            key_count=args.keys, value_count=args.values,
        )
        targets = episode.answers.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(*_inputs(episode, device))
        F.cross_entropy(logits.flatten(0, 1), targets.flatten()).backward()
        optimizer.step()
    _sync(device)
    elapsed = time.perf_counter() - start
    evaluations = []
    for bindings in args.eval_bindings:
        for rewrites in dict.fromkeys((0, math.ceil(bindings * args.eval_rewrite_fraction))):
            eval_rng = torch.Generator().manual_seed(seed + 2)
            evaluations.append(evaluate(model, bindings, rewrites, args, eval_rng, device))
    return {
        "architecture": architecture,
        "seed": seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_query_targets": args.steps * args.batch_size * args.queries,
        "train_episodes_per_second": (args.steps - args.warmup) * args.batch_size / elapsed,
        "write_rate": model.write_logit.sigmoid().item() if architecture == "delta" else None,
        "recency": model.recency.item() if architecture == "attention" else None,
        "eval": evaluations,
        "long_stream": [
            evaluate_long_stream(model, length, args.stream_bindings, seed + 3, device)
            for length in args.stream_lengths
        ] if architecture != "attention" else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architectures", choices=_ARCHITECTURES, nargs="+", default=list(_ARCHITECTURES))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--keys", type=int, default=64)
    parser.add_argument("--values", type=int, default=16)
    parser.add_argument("--width", type=int, default=32, help="Key address width")
    parser.add_argument("--value-width", type=int, help="Value width, defaults to key width")
    parser.add_argument("--write-chunk", type=int, default=32)
    parser.add_argument("--bindings", type=int, default=16)
    parser.add_argument("--rewrites", type=int, default=8)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--eval-bindings", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--eval-rewrite-fraction", type=float, default=0.5)
    parser.add_argument("--eval-batches", type=int, default=12)
    parser.add_argument("--stream-lengths", type=int, nargs="+", default=[])
    parser.add_argument("--stream-bindings", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    if not 0 <= args.warmup < args.steps:
        parser.error("warmup must be nonnegative and below steps")
    if min(args.width, args.write_chunk, args.batch_size, args.eval_batches, args.threads) < 1:
        parser.error("width, write-chunk, batch-size, eval-batches and threads must be positive")
    if args.value_width is not None and args.value_width < 1:
        parser.error("value-width must be positive")
    if not 1 <= args.queries <= args.bindings <= args.keys or args.values < 2:
        parser.error("require 1 <= queries <= bindings <= keys and at least two possible values")
    if any(not 1 <= count <= args.keys for count in args.eval_bindings):
        parser.error("eval-bindings must be within the available key count")
    if not 0 <= args.eval_rewrite_fraction <= 1 or args.rewrites < 0:
        parser.error("rewrites must be nonnegative and eval-rewrite-fraction must be within 0..1")
    longest_eval = max(
        bindings + math.ceil(bindings * args.eval_rewrite_fraction) + min(args.queries, bindings)
        for bindings in args.eval_bindings
    )
    if max(args.bindings + args.rewrites + args.queries, longest_eval) > MAX_CONTEXT:
        parser.error(f"episodes must fit in the {MAX_CONTEXT:,}-event context")
    if args.stream_lengths:
        if not 2 <= args.stream_bindings <= args.keys:
            parser.error("stream-bindings must be between two and the available key count")
        if any(not 2 * args.stream_bindings <= length <= MAX_CONTEXT for length in args.stream_lengths):
            parser.error(f"stream length must fit initial writes and queries and stay within {MAX_CONTEXT:,}")
        if not any(architecture != "attention" for architecture in args.architectures):
            parser.error("long streams require a fixed-size memory architecture")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be positive and finite")

    torch.set_num_threads(args.threads)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    print(json.dumps({
        "torch": str(torch.__version__),
        "device": str(device),
        "config": vars(args),
        "results": [
            train(architecture, seed, args, device)
            for seed in args.seeds for architecture in args.architectures
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
