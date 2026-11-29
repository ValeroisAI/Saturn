"""Bounded-memory streaming benchmark for ReflexMemory up to 1,000,000 tokens."""

import argparse
import json
import platform
import random
import statistics
import time
from collections.abc import Callable, Sequence

from . import MAX_CONTEXT, ReflexMemory

_MAX_STREAM_LENGTH = MAX_CONTEXT
_WORKLOADS = ("reuse", "pressure")

_MASK60 = (1 << 60) - 1
_MASK26 = (1 << 26) - 1
_MASK32 = (1 << 32) - 1
_TAG_HOT = 1
_TAG_DISTINCT = 2
_TAG_UNSEEN = 3
_SEED_SALT_STEP = 0x9E3779B97F4A7C15


def _stream_key(seed_bits: int, tag: int, idx: int) -> int:
    """Bijective 60-bit key mapping so hot, distinct, and unseen tags never collide."""
    x = ((tag & 0x3) << 58) | ((seed_bits & _MASK26) << 32) | (idx & _MASK32)
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK60
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK60
    return (x ^ (x >> 31)) & _MASK60


def _median_us(run: Callable[[], object], repeats: int, operations: int = 1) -> float:
    run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        run()
        times.append((time.perf_counter_ns() - start) / operations / 1000.0)
    return round(statistics.median(times), 3)


def _evaluate_probes(
    reflex: ReflexMemory, probes: list[tuple[int, int | None]]
) -> dict[str, int]:
    hits = 0
    misses = 0
    correct = 0
    false_hits = 0
    for key, expected in probes:
        result = reflex.read(key)
        if result is None:
            misses += 1
        else:
            hits += 1
        if result == expected:
            correct += 1
        elif result is not None:
            false_hits += 1
    return {
        "probes": len(probes),
        "hits": hits,
        "misses": misses,
        "correct": correct,
        "false_hits": false_hits,
    }


def _reservoir_push(
    reservoir: list[tuple[int, int | None]],
    seen_count: int,
    item: tuple[int, int | None],
    limit: int,
    rng: random.Random,
) -> int:
    if seen_count < limit:
        reservoir.append(item)
    else:
        slot = rng.randrange(seen_count + 1)
        if slot < limit:
            reservoir[slot] = item
    return seen_count + 1


def _validate_params(
    length: int,
    workload: str,
    banks: int,
    slots_per_bank: int,
    hot_keys: int,
    hot_stride: int,
    queries_per_group: int,
    inline_probes: int,
    repeats: int,
) -> None:
    if not 1 <= length <= _MAX_STREAM_LENGTH:
        raise ValueError(f"length must be between 1 and {_MAX_STREAM_LENGTH}")
    if workload not in _WORKLOADS:
        raise ValueError(f"workload must be one of {_WORKLOADS}")
    for name, value in (
        ("banks", banks),
        ("slots_per_bank", slots_per_bank),
        ("hot_keys", hot_keys),
        ("hot_stride", hot_stride),
        ("queries_per_group", queries_per_group),
        ("repeats", repeats),
    ):
        if value < 1:
            raise ValueError(f"{name} must be positive")
    if inline_probes < 0:
        raise ValueError("inline_probes must be non-negative")


def run_stream_case(
    length: int,
    workload: str,
    seed: int,
    banks: int = 4,
    slots_per_bank: int = 256,
    hot_keys: int = 64,
    hot_stride: int = 8,
    queries_per_group: int = 64,
    inline_probes: int = 64,
    repeats: int = 7,
) -> dict:
    """Stream `length` incremental writes through ReflexMemory and verify recall."""
    _validate_params(
        length,
        workload,
        banks,
        slots_per_bank,
        hot_keys,
        hot_stride,
        queries_per_group,
        inline_probes,
        repeats,
    )

    reflex = ReflexMemory(banks, slots_per_bank)
    stream_rng = random.Random(seed)
    sample_rng = random.Random(seed ^ 0xA5A5A5A5)
    seed_bits = ((seed * _SEED_SALT_STEP) >> 32) & _MASK26

    hot_key_pool = [_stream_key(seed_bits, _TAG_HOT, i) for i in range(hot_keys)]
    hot_oracle: dict[int, int] = {}
    old_probes: list[tuple[int, int | None]] = []
    recent_probes: list[tuple[int, int | None]] = []
    old_seen = 0
    recent_seen = 0

    hot_writes = 0
    distinct_writes = 0
    distinct_idx = 0

    num_segments = max(1, min(length, inline_probes)) if inline_probes > 0 else 1
    inline_checked = 0
    inline_hits = 0
    inline_false_hits = 0
    write_ns = 0

    for seg in range(num_segments):
        seg_start = (seg * length) // num_segments
        seg_end = ((seg + 1) * length) // num_segments
        t0 = time.perf_counter_ns()
        for step in range(seg_start, seg_end):
            value = stream_rng.randrange(256)
            if workload == "reuse" or (step % hot_stride) == (hot_stride - 1):
                key = hot_key_pool[stream_rng.randrange(hot_keys)]
                hot_oracle[key] = value
                hot_writes += 1
            else:
                key = _stream_key(seed_bits, _TAG_DISTINCT, distinct_idx)
                distinct_idx += 1
                distinct_writes += 1
                age = length - 1 - step
                if age * 10 >= length * 9:
                    old_seen = _reservoir_push(
                        old_probes, old_seen, (key, value), queries_per_group, sample_rng
                    )
                elif age * 10 < length:
                    recent_seen = _reservoir_push(
                        recent_probes, recent_seen, (key, value), queries_per_group, sample_rng
                    )
            reflex.write(key, value)
        write_ns += time.perf_counter_ns() - t0

        if inline_probes > 0 and hot_oracle:
            hot_items = list(hot_oracle.items())
            probe_key, expected = hot_items[sample_rng.randrange(len(hot_items))]
            result = reflex.read(probe_key)
            inline_checked += 1
            if result == expected:
                inline_hits += 1
            elif result is not None:
                inline_false_hits += 1

    hot_items = list(hot_oracle.items())
    if len(hot_items) > queries_per_group:
        hot_probes: list[tuple[int, int | None]] = sample_rng.sample(hot_items, queries_per_group)
    else:
        hot_probes = list(hot_items)
    unseen_probes: list[tuple[int, int | None]] = [
        (_stream_key(seed_bits, _TAG_UNSEEN, i), None) for i in range(queries_per_group)
    ]

    probes = {
        "hot": _evaluate_probes(reflex, hot_probes),
        "recent_distinct": _evaluate_probes(reflex, recent_probes),
        "old": _evaluate_probes(reflex, old_probes),
        "unseen": _evaluate_probes(reflex, unseen_probes),
    }

    decode_pool = [
        key
        for group in (hot_probes, recent_probes, old_probes, unseen_probes)
        for key, _ in group
    ]
    sample_rng.shuffle(decode_pool)
    decode_keys = decode_pool * max(1, 256 // len(decode_pool))
    decode_us_per_query = _median_us(
        lambda: [reflex.read(key) for key in decode_keys], repeats, len(decode_keys)
    )

    write_elapsed_s = write_ns / 1_000_000_000.0
    throughput = round(length / write_elapsed_s, 1) if write_elapsed_s > 0 else 0.0

    return {
        "workload": workload,
        "length": length,
        "seed": seed,
        "banks": banks,
        "slots_per_bank": slots_per_bank,
        "capacity_slots": banks * slots_per_bank,
        "state_bytes": reflex.state_bytes,
        "write_elapsed_s": round(write_elapsed_s, 6),
        "write_throughput_ops_per_s": throughput,
        "decode_us_per_query": decode_us_per_query,
        "events": {
            "stream_length": length,
            "hot_writes": hot_writes,
            "distinct_writes": distinct_writes,
            "distinct_keys_seen": len(hot_oracle) + distinct_writes,
            "evictions": reflex.evictions,
            "inline_hot_probes": inline_checked,
            "inline_hot_hits": inline_hits,
            "inline_hot_false_hits": inline_false_hits,
        },
        "probes": probes,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[256_000, 1_000_000])
    parser.add_argument("--workloads", choices=_WORKLOADS, nargs="+", default=list(_WORKLOADS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--banks", type=int, default=4)
    parser.add_argument("--slots-per-bank", type=int, default=256)
    parser.add_argument("--hot-keys", type=int, default=64)
    parser.add_argument("--hot-stride", type=int, default=8)
    parser.add_argument("--queries-per-group", type=int, default=64)
    parser.add_argument("--inline-probes", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if any(not 1 <= length <= _MAX_STREAM_LENGTH for length in args.lengths):
        parser.error(f"lengths must be between 1 and {_MAX_STREAM_LENGTH}")
    for field in (
        "banks",
        "slots_per_bank",
        "hot_keys",
        "hot_stride",
        "queries_per_group",
        "repeats",
    ):
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.inline_probes < 0:
        parser.error("--inline-probes must be non-negative")

    results = [
        run_stream_case(
            length=length,
            workload=workload,
            seed=seed,
            banks=args.banks,
            slots_per_bank=args.slots_per_bank,
            hot_keys=args.hot_keys,
            hot_stride=args.hot_stride,
            queries_per_group=args.queries_per_group,
            inline_probes=args.inline_probes,
            repeats=args.repeats,
        )
        for workload in args.workloads
        for length in args.lengths
        for seed in args.seeds
    ]
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "max_stream_length": _MAX_STREAM_LENGTH,
                "config": vars(args),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
