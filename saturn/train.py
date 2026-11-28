"""Train matched small causal models on associative recall or UTF-8 bytes."""

import argparse
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from . import MAX_CONTEXT
from .model import CausalLM, ModelConfig

_KEYS = 32
_VALUES = 16
_WRITE = _KEYS + _VALUES
_QUERY = _WRITE + 1
_FILLER = _QUERY + 1
_VOCAB = _FILLER + 4


@dataclass(frozen=True)
class Batch:
    tokens: Tensor
    targets: Tensor
    answer_positions: Tensor | None = None
    earlier_writes: Tensor | None = None

    def to(self, device: torch.device) -> "Batch":
        if self.answer_positions is None:
            return Batch(self.tokens.to(device), self.targets.to(device))
        return Batch(self.tokens.to(device), self.targets.to(device),
                     self.answer_positions.to(device), self.earlier_writes.to(device))


def recall_batch(length: int, batch_size: int, rng: torch.Generator) -> Batch:
    """Sample separate bindings per row and query each selected key once."""
    writes = min(_KEYS, length // 6)
    queries = min(8, writes)
    keys = torch.rand(batch_size, _KEYS, generator=rng).argsort(dim=1)[:, :writes]
    values = _KEYS + torch.randint(_VALUES, (batch_size, writes), generator=rng)
    lookup_order = torch.rand(batch_size, writes, generator=rng).argsort(dim=1)[:, :queries]

    prefix = torch.stack((torch.full_like(keys, _WRITE), keys, values), dim=-1).flatten(1)
    query_keys, query_values = keys.gather(1, lookup_order), values.gather(1, lookup_order)
    suffix = torch.stack(
        (torch.full_like(query_keys, _QUERY), query_keys, query_values), dim=-1,
    ).flatten(1)
    fillers = length + 1 - prefix.size(1) - suffix.size(1)
    noise = _FILLER + torch.randint(4, (batch_size, fillers), generator=rng)
    sequence = torch.cat((prefix, noise, suffix), dim=1)
    positions = prefix.size(1) + fillers + 1 + 3 * torch.arange(queries)
    return Batch(sequence[:, :-1], sequence[:, 1:], positions, 2 * lookup_order < writes)


def text_batch(corpus: Tensor, length: int, batch_size: int, rng: torch.Generator) -> Batch:
    starts = torch.randint(corpus.numel() - length, (batch_size, 1), generator=rng)
    sequence = corpus[starts + torch.arange(length + 1)]
    return Batch(sequence[:, :-1], sequence[:, 1:])


def make_batch(
    corpus: Tensor | None, length: int, batch_size: int, rng: torch.Generator, device: torch.device,
) -> Batch:
    if corpus is None:
        return recall_batch(length, batch_size, rng).to(device)
    return text_batch(corpus, length, batch_size, rng).to(device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model: CausalLM, corpus: Tensor | None, length: int, args, seed: int, device) -> dict:
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    token_loss, answer_loss = [], []
    correct = {"earlier": 0, "later": 0}
    totals = {"earlier": 0, "later": 0}
    for _ in range(args.eval_batches):
        batch = make_batch(corpus, length, args.batch_size, rng, device)
        logits = model(batch.tokens)
        token_loss.append(F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten()).item())
        if batch.answer_positions is not None:
            answers = logits[:, batch.answer_positions]
            expected = batch.targets[:, batch.answer_positions]
            answer_loss.append(F.cross_entropy(answers.flatten(0, 1), expected.flatten()).item())
            matches = answers.argmax(dim=-1) == expected
            for label, mask in (("earlier", batch.earlier_writes), ("later", ~batch.earlier_writes)):
                correct[label] += (matches & mask).sum().item()
                totals[label] += mask.sum().item()

    loss = statistics.mean(token_loss)
    result = {"length": length, "loss": loss, "perplexity": math.exp(loss)}
    if answer_loss:
        result.update(
            answer_loss=statistics.mean(answer_loss),
            recall={label: {"correct": correct[label], "queries": totals[label]} for label in correct},
        )
    return result


def train_one(architecture: str, seed: int, datasets, config: ModelConfig, args, device) -> dict:
    train_corpus, eval_corpus = datasets
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    model = CausalLM(config, architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    baseline = [evaluate(model, eval_corpus, length, args, seed + 2, device)
                for length in args.eval_lengths]
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(args.steps):
        if step == args.warmup:
            _sync(device)
            start = time.perf_counter()
        batch = make_batch(train_corpus, args.length, args.batch_size, rng, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        if batch.answer_positions is not None:
            answer_logits = logits[:, batch.answer_positions]
            answer_targets = batch.targets[:, batch.answer_positions]
            query_loss = F.cross_entropy(answer_logits.flatten(0, 1), answer_targets.flatten())
            loss = (loss + query_loss) / 2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    _sync(device)
    elapsed = time.perf_counter() - start
    training_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    metrics = [evaluate(model, eval_corpus, length, args, seed + 2, device)
               for length in args.eval_lengths]
    return {
        "architecture": architecture,
        "seed": seed,
        "parameters": parameter_count,
        "training_tokens": args.steps * args.batch_size * args.length,
        "train_tokens_per_second": (args.steps - args.warmup) * args.batch_size * args.length / elapsed,
        "timed_seconds": elapsed,
        "cuda_peak_allocated_bytes": training_peak,
        "initial_eval": baseline,
        "eval": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, help="Normalize CRLF and hold out the final 10%% of bytes")
    parser.add_argument("--architectures", nargs="+", choices=("attention", "reflex"),
                        default=["attention", "reflex"])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5, help="Optimizer steps excluded from timing")
    parser.add_argument("--eval-batches", type=int, default=12)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--eval-lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()

    if not 0 <= args.warmup < args.steps:
        parser.error("warmup must be nonnegative and below steps")
    if min(args.batch_size, args.eval_batches, args.threads) < 1:
        parser.error("batch-size, eval-batches and threads must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be positive and finite")
    minimum = 1 if args.text else 12
    if not all(minimum <= length <= MAX_CONTEXT for length in [args.length, *args.eval_lengths]):
        parser.error(f"all lengths must be within {minimum}..{MAX_CONTEXT}")

    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    train_corpus = eval_corpus = None
    corpus = None
    if args.text:
        content = bytearray(args.text.read_bytes().replace(b"\r\n", b"\n"))
        boundary = len(content) * 9 // 10
        if boundary <= args.length or len(content) - boundary <= max(args.eval_lengths):
            parser.error("text must provide train and held-out splits longer than their context lengths")
        tokens = torch.frombuffer(content, dtype=torch.uint8).to(torch.long)
        train_corpus, eval_corpus = tokens[:boundary], tokens[boundary:]
        corpus = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "train_bytes": boundary,
            "held_out_bytes": len(content) - boundary,
        }
    try:
        config = ModelConfig(256 if args.text else _VOCAB, args.width, args.layers, args.heads)
    except ValueError as error:
        parser.error(str(error))

    results = [
        train_one(architecture, seed, (train_corpus, eval_corpus), config, args, device)
        for seed in args.seeds for architecture in args.architectures
    ]
    print(json.dumps({
        "torch": str(torch.__version__),
        "device": str(device),
        "workload": "byte-level" if args.text else "associative-recall",
        "corpus": corpus,
        "config": vars(args),
        "results": results,
    }, default=str, indent=2))


if __name__ == "__main__":
    main()
