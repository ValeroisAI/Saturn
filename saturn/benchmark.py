"""Compare causal integer recall against a frozen-prefix SDPA baseline."""

import argparse
import json
import platform
import random
import statistics
import time
from collections.abc import Callable

import torch
from torch.nn.functional import scaled_dot_product_attention

from .memory import ReflexMemory

_KEY_BITS = 30
_MAX_PREFIX = 32768
_RECENCY_STEP = 16
_WORKLOADS = ("reuse", "expanding")


class AttentionMemory:
    """Full attention over a frozen prefix of writes, with handcrafted Q/K/V."""

    def __init__(self, writes: list[tuple[int, int]]):
        keys, values = zip(*writes) if writes else ((), ())
        self._bits = torch.arange(_KEY_BITS)
        size = len(writes)
        # Matching bits cancel the constant offset. A mismatch costs more
        # than the largest recency bonus, so the zero sentinel wins on misses.
        margin = _RECENCY_STEP * (size + 1)
        self._keys = torch.zeros((1, 1, size + 1, _KEY_BITS + 2), dtype=torch.float32)
        self._keys[0, 0, 1:, :_KEY_BITS] = self._encode(keys) * margin
        self._keys[0, 0, 1:, _KEY_BITS] = -_KEY_BITS * margin
        self._keys[0, 0, 1:, _KEY_BITS + 1] = _RECENCY_STEP * torch.arange(1, size + 1)
        self._values = torch.zeros_like(self._keys)
        self._values[0, 0, 1:, 0] = torch.as_tensor(values, dtype=torch.float32) + 1

    def _encode(self, keys: tuple[int, ...]) -> torch.Tensor:
        ids = torch.as_tensor(keys, dtype=torch.int64)
        return ((ids[:, None] >> self._bits) & 1) * 2 - 1

    def prepare(self, key: int) -> torch.Tensor:
        query = torch.ones((1, 1, 1, _KEY_BITS + 2), dtype=self._keys.dtype)
        query[0, 0, 0, :_KEY_BITS] = self._encode((key,))[0]
        return query

    def read(self, query: torch.Tensor) -> int | None:
        result = scaled_dot_product_attention(query, self._keys, self._values, scale=1.0)
        encoded_value = round(result[0, 0, 0, 0].item())
        return encoded_value - 1 if encoded_value else None

    @property
    def state_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in (self._keys, self._values))


def make_workload(
    length: int, workload: str, seed: int, queries_per_group: int
) -> tuple[list[tuple[int, int]], dict[str, list[int]]]:
    rng = random.Random(seed)
    key_count = min(length, 64) if workload == "reuse" else length
    keys = rng.sample(range(1 << _KEY_BITS), key_count + queries_per_group)
    writes: list[tuple[int, int]] = []
    for position in range(length):
        if workload == "reuse":
            key = keys[rng.randrange(key_count)]
        elif position % 8 == 7:
            key = writes[rng.randrange(position)][0]
        else:
            key = keys[position]
        writes.append((key, rng.randrange(256)))

    latest_position = {key: position for position, (key, _) in enumerate(writes)}
    groups = {"recent": [], "middle": [], "old": [], "unseen": keys[key_count:]}
    for key, position in latest_position.items():
        age = length - 1 - position
        if age * 10 < length:
            groups["recent"].append(key)
        elif age * 10 >= length * 9:
            groups["old"].append(key)
        else:
            groups["middle"].append(key)
    return writes, {
        group: rng.sample(members, min(len(members), queries_per_group))
        for group, members in groups.items()
    }


def _median_us(run: Callable[[], object], repeats: int, operations: int = 1) -> float:
    run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        run()
        times.append((time.perf_counter_ns() - start) / operations / 1000)
    return round(statistics.median(times), 3)


def _prefill_reflex(writes: list[tuple[int, int]], banks: int, slots: int) -> ReflexMemory:
    memory = ReflexMemory(banks, slots)
    for key, value in writes:
        memory.write(key, value)
    return memory


@torch.inference_mode()
def run_case(
    length: int, workload: str, seed: int, banks: int, slots: int,
    queries_per_group: int, repeats: int,
) -> dict:
    writes, queries = make_workload(length, workload, seed, queries_per_group)
    oracle = dict(writes)
    reflex = _prefill_reflex(writes, banks, slots)
    attention = AttentionMemory(writes)
    prepared = {key: attention.prepare(key) for group in queries.values() for key in group}
    quality = {}
    for group, keys in queries.items():
        expected = [oracle.get(key) for key in keys]
        reflex_results = [reflex.read(key) for key in keys]
        attention_results = [attention.read(prepared[key]) for key in keys]
        if attention_results != expected:
            raise RuntimeError(f"SDPA diverged from the oracle in {workload}/{length}/{seed}/{group}")
        quality[group] = {
            "queries": len(keys),
            "reflex_correct": sum(result == answer for result, answer in zip(reflex_results, expected)),
            "attention_correct": len(attention_results),
            "reflex_false_hits": sum(
                result is not None and result != answer
                for result, answer in zip(reflex_results, expected)
            ),
        }

    key_order = list(prepared)
    random.Random(seed).shuffle(key_order)
    decode_keys = key_order * max(1, 256 // len(key_order))
    decode_queries = [prepared[key] for key in decode_keys]
    return {
        "writes": length,
        "distinct_keys": len(oracle),
        "workload": workload,
        "seed": seed,
        "evictions": reflex.evictions,
        "quality": quality,
        "reflex": {
            "state_bytes": reflex.state_bytes,
            "prefill_us": _median_us(lambda: _prefill_reflex(writes, banks, slots), repeats),
            "decode_us_per_query": _median_us(
                lambda: [reflex.read(key) for key in decode_keys], repeats, len(decode_keys),
            ),
        },
        "attention": {
            "state_bytes": attention.state_bytes,
            "prefill_us": _median_us(lambda: AttentionMemory(writes), repeats),
            "decode_us_per_query": _median_us(
                lambda: [attention.read(query) for query in decode_queries], repeats, len(decode_queries),
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--workloads", choices=_WORKLOADS, nargs="+", default=list(_WORKLOADS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--banks", type=int, default=4)
    parser.add_argument("--slots-per-bank", type=int, default=256)
    parser.add_argument("--queries-per-group", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if any(not 1 <= length <= _MAX_PREFIX for length in args.lengths):
        parser.error(f"lengths must be between 1 and {_MAX_PREFIX}")
    for field in ("banks", "slots_per_bank", "queries_per_group", "repeats", "threads"):
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if max(args.lengths) + args.queries_per_group > 1 << _KEY_BITS:
        parser.error("length plus queries per group exceeds the key space")

    torch.set_num_threads(args.threads)
    results = [
        run_case(length, workload, seed, args.banks, args.slots_per_bank,
                 args.queries_per_group, args.repeats)
        for workload in args.workloads
        for length in args.lengths
        for seed in args.seeds
    ]
    print(json.dumps({
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": "cpu",
        "config": vars(args),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
