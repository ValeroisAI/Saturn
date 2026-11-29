"""Read-only recall sweeps over saved Saturn checkpoints on the 86-token grammar."""

import argparse
import dataclasses
import json
import math
import pickle
from argparse import Namespace
from pathlib import Path

import torch

from . import MAX_CONTEXT
from .checkpoint import load_checkpoint
from .token_episode import token_vocab_size
from .train import evaluate, evaluate_stream

_RECURRENT = ("reflex", "delta")
_KEY_COUNT = 64
_VALUE_COUNT = 16


def _parse_pair(text: str) -> tuple[int, int]:
    try:
        key, value = map(int, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("a pair must be KEY:VALUE") from error
    if not 0 <= key < _KEY_COUNT or not 0 <= value < _VALUE_COUNT:
        raise argparse.ArgumentTypeError("pair key must be in 0..63 and value in 0..15")
    return key, value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--bindings", type=int, nargs="+", required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--rewrites-per-key", type=float, default=0.0,
                        help="Rewrites per binding, rounded to the nearest whole rewrite")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--key-noise", type=float, default=0.0,
                        help="Fraction of the context gap replaced by standalone keys")
    parser.add_argument("--pair-noise", type=float, default=0.0,
                        help="Probability of an unmarked key/value pair per context gap pair slot")
    parser.add_argument("--stream-lengths", type=int, nargs="+", default=[])
    parser.add_argument("--stream-key-noise", type=float, default=0.0)
    parser.add_argument("--stream-pair-noise", type=float, default=0.0,
                        help="Probability of an unmarked key/value pair per streaming gap pair slot")
    parser.add_argument("--stream-pair-cycle", type=_parse_pair, nargs="+", default=(),
                        metavar="KEY:VALUE", help="Repeat the supplied pairs across the streaming gap")
    parser.add_argument("--stream-measure-drift", action="store_true",
                        help="Report relative memory drift before the query suffix")
    parser.add_argument("--stream-eval-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--threads", type=int, default=1)
    return parser


def _specs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[tuple[int, int, int]]:
    """Validate the sweep and return (bindings, rewrites, queries) per bindings value."""
    if min(args.eval_batch_size, args.eval_batches, args.threads, args.stream_eval_repeats) < 1:
        parser.error("batch size, batches, threads and stream-eval-repeats must be positive")
    if args.queries < 1:
        parser.error("queries must be positive")
    if not math.isfinite(args.rewrites_per_key) or args.rewrites_per_key < 0:
        parser.error("rewrites-per-key must be finite and nonnegative")
    for name in ("key_noise", "pair_noise", "stream_key_noise", "stream_pair_noise"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"{name.replace('_', '-')} must be within 0..1")
    if args.stream_key_noise and not args.stream_lengths:
        parser.error("stream-key-noise requires stream-lengths")
    if args.stream_pair_noise and not args.stream_lengths:
        parser.error("stream-pair-noise requires stream-lengths")
    if (args.stream_pair_cycle or args.stream_measure_drift) and not args.stream_lengths:
        parser.error("stream-pair-cycle and stream-measure-drift require stream-lengths")
    if args.key_noise and args.pair_noise:
        parser.error("choose standalone keys or key/value pairs for the context gap")
    if sum(map(bool, (args.stream_key_noise, args.stream_pair_noise, args.stream_pair_cycle))) > 1:
        parser.error("choose one distractor scheme for the streaming gap")
    if args.stream_eval_repeats != 1 and not args.stream_lengths:
        parser.error("stream-eval-repeats requires stream-lengths")
    if len(set(args.checkpoints)) != len(args.checkpoints):
        parser.error("checkpoints must be distinct")
    specs = []
    for bindings in args.bindings:
        if not 1 <= bindings <= _KEY_COUNT:
            parser.error(f"bindings must be within 1..{_KEY_COUNT}")
        rewrites = bindings * args.rewrites_per_key
        if rewrites > MAX_CONTEXT // 3:
            parser.error("rewrite count exceeds the largest supported context")
        spec = (bindings, round(rewrites), min(args.queries, bindings))
        specs.append(spec)
        for length in args.lengths:
            if not 1 <= length <= MAX_CONTEXT or 3 * sum(spec) > length + 1:
                parser.error(f"length {length} cannot hold bindings/rewrites/queries {spec}")
        for length in args.stream_lengths:
            if not 3 * sum(spec) - 1 <= length <= MAX_CONTEXT:
                parser.error(f"stream length {length} cannot hold bindings/rewrites/queries {spec}")
    return specs


def _check_fit(path: Path, model, args: argparse.Namespace) -> None:
    config = model.config
    if config.vocab_size != token_vocab_size():
        raise SystemExit(
            f"{path}: vocab_size {config.vocab_size} is not the {token_vocab_size()}-token recall grammar"
        )
    needed = max(args.lengths)
    if model.architecture in _RECURRENT and args.stream_lengths:
        needed = max(needed, max(args.stream_lengths))
    if config.max_context < needed:
        raise SystemExit(f"{path}: max_context {config.max_context} is below required {needed}")


def run(args: argparse.Namespace, specs: list[tuple[int, int, int]]) -> dict:
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    checkpoints = []
    for path in args.checkpoints:
        model = load_checkpoint(path, device)
        _check_fit(path, model, args)
        model.requires_grad_(False)
        streams = bool(args.stream_lengths) and model.architecture in _RECURRENT
        results = []
        for bindings, rewrites, queries in specs:
            spec = (bindings, rewrites, queries)
            eval_args = Namespace(
                eval_episode=spec, eval_batches=args.eval_batches, eval_batch_size=args.eval_batch_size,
                hide_query_answers=True, recall_key_noise=args.key_noise,
                recall_pair_noise=args.pair_noise, stream_key_noise=args.stream_key_noise,
                stream_pair_noise=args.stream_pair_noise,
            )
            base = {"bindings": bindings, "rewrites": rewrites, "queries": queries}
            for length in args.lengths:
                results.append({**base, "mode": "context", "key_noise": args.key_noise,
                                "pair_noise": args.pair_noise,
                                **evaluate(model, None, length, eval_args, args.seed + 2, device)})
            if streams:
                for length in args.stream_lengths:
                    for repeat in range(args.stream_eval_repeats):
                        seed = args.seed + 3 + 1009 * repeat
                        results.append({**base, "mode": "stream", "repeat": repeat,
                                        "key_noise": args.stream_key_noise, "pair_noise": args.stream_pair_noise,
                                        **evaluate_stream(model, length, eval_args, seed, device,
                                                          pair_cycle=args.stream_pair_cycle,
                                                          measure_drift=args.stream_measure_drift)})
        checkpoints.append({
            "path": str(path),
            "architecture": model.architecture,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "config": dataclasses.asdict(model.config),
            "stream_skipped": bool(args.stream_lengths) and not streams,
            "results": results,
        })
    return {
        "torch": str(torch.__version__),
        "seed": args.seed,
        "config": vars(args),
        "checkpoints": checkpoints,
    }


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    specs = _specs(args, parser)
    try:
        result = run(args, specs)
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    print(json.dumps(result, default=str, indent=2))


if __name__ == "__main__":
    main()
