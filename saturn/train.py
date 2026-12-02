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
from .checkpoint import save_checkpoint
from .distractors import inject_key_value_pairs
from .model import CausalLM, ModelConfig
from .token_episode import make_token_episode, token_vocab_size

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
    rewritten: Tensor | None = None
    write_positions: Tensor | None = None

    def to(self, device: torch.device) -> "Batch":
        fields = (self.tokens, self.targets, self.answer_positions, self.earlier_writes,
                  self.rewritten, self.write_positions)
        return Batch(*(tensor.to(device) if tensor is not None else None for tensor in fields))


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


def _with_key_noise(filler: Tensor, probability: float, rng: torch.Generator) -> tuple[Tensor, Tensor]:
    selected = torch.rand(filler.shape, generator=rng) < probability
    keys = torch.randint(64, filler.shape, generator=rng)
    return torch.where(selected, keys, filler), selected


def make_batch(
    corpus: Tensor | None, length: int, batch_size: int, rng: torch.Generator, device: torch.device,
    episode_spec: tuple[int, int, int] | None = None, hide_query_answers: bool = False,
    key_noise: float = 0.0, noise_rng: torch.Generator | None = None,
    pair_noise: float = 0.0,
) -> Batch:
    if episode_spec is not None:
        episode = make_token_episode(length, batch_size, *episode_spec, rng)
        tokens, targets = episode.tokens, episode.targets
        if key_noise or pair_noise:
            start, stop = episode.write_positions[-1].item() + 1, episode.answer_positions[0].item() - 1
            inject = inject_key_value_pairs if pair_noise else _with_key_noise
            noisy, _ = inject(tokens[:, start:stop], pair_noise or key_noise,
                              rng if noise_rng is None else noise_rng)
            tokens, targets = tokens.clone(), targets.clone()
            tokens[:, start:stop] = noisy
            targets[:, start - 1:stop - 1] = noisy
        if hide_query_answers:
            tokens = tokens.clone()
            previous_answers = episode.answer_positions + 1
            tokens[:, previous_answers[previous_answers < length]] = token_vocab_size() - 1
        return Batch(
            tokens, targets, episode.answer_positions, episode.is_older,
            episode.rewritten, episode.write_positions,
        ).to(device)
    if corpus is None:
        return recall_batch(length, batch_size, rng).to(device)
    return text_batch(corpus, length, batch_size, rng).to(device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mean_squared_address_overlap(addresses: Tensor) -> Tensor:
    """Off-diagonal mean square using the smaller of row and column Gram matrices."""
    count, width = addresses.shape
    if count < 2:
        return addresses.sum() * 0
    transposed = addresses.transpose(0, 1)
    gram = addresses @ transposed if count <= width else transposed @ addresses
    diagonal = addresses.square().sum(dim=1).square().sum()
    return (gram.square().sum() - diagonal) / (count * (count - 1))


def _address_overlap(model: CausalLM) -> Tensor:
    block = model.blocks[0]
    addresses = block.mixer.project_addresses(block.mix_norm(model.embedding.weight))
    return mean_squared_address_overlap(addresses)


def _gap_bounds(length: int, episode: tuple[int, int, int]) -> tuple[int, int]:
    bindings, rewrites, queries = episode
    return 3 * (bindings + rewrites), length - (3 * queries - 1)


def gap_write_rate(model: CausalLM, tokens: Tensor, episode: tuple[int, int, int]) -> Tensor:
    """Average first-layer write rates on structured distractor tokens."""
    start, end = _gap_bounds(tokens.size(1), episode)
    block = model.blocks[0]
    # The gate looks two tokens back, including at the start of the gap.
    local = block.mix_norm(model.embedding(tokens[:, start - 2:end]))
    return block.mixer.write_probabilities(local)[:, 2:].mean()


def write_context_margin_loss(model: CausalLM) -> Tensor:
    """Train the first-layer sparse product gate on all structured context tokens."""
    block = model.blocks[0]
    features = block.mix_norm(model.embedding.weight)
    context = block.mixer._gate(features, features)[:, 1]
    write_marker = token_vocab_size() - 6
    unmarked = torch.cat((context[:write_marker], context[write_marker + 1:]))
    # The sparse factor reaches 0 and 1 at logits -log(11) and +log(11).
    margin = 2.5
    return (margin + unmarked.amax()).relu() + (margin - context[write_marker]).relu()


def _relative_memory_drift(before: Tensor, after: Tensor) -> Tensor:
    dimensions = tuple(range(1, before.ndim))
    change = (after - before).square().sum(dim=dimensions)
    return change / (1 + before.detach().square().sum(dim=dimensions))


def forward_with_memory_drift(
    model: CausalLM, tokens: Tensor, episode: tuple[int, int, int],
) -> tuple[Tensor, Tensor]:
    """Capture differentiable memory states on either side of the synthetic gap."""
    gap_start, gap_end = _gap_bounds(tokens.size(1), episode)
    if gap_start == gap_end:
        logits = model(tokens)
        return logits, logits.new_zeros(())
    logits, layers = model.forward_with_memory_snapshots(tokens, (gap_start, gap_end))
    drift = [_relative_memory_drift(start, end) for start, end in layers]
    return logits, torch.stack(drift).mean()


@torch.inference_mode()
def evaluate(
    model: CausalLM, corpus: Tensor | None, length: int, args, seed: int, device, *,
    measure_drift: bool = False,
) -> dict:
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator().manual_seed(seed ^ 0xCA51)
    token_loss, answer_loss, drift_values = [], [], []
    correct = {"earlier": 0, "later": 0}
    totals = {"earlier": 0, "later": 0}
    if args.eval_episode is not None:
        correct.update(original=0, rewritten=0)
        totals.update(original=0, rewritten=0)
    gates = {}
    gate_activity = {}
    for _ in range(args.eval_batches):
        batch = make_batch(corpus, length, args.eval_batch_size, rng, device,
                           args.eval_episode, args.hide_query_answers, args.recall_key_noise, noise_rng,
                           pair_noise=args.recall_pair_noise)
        if measure_drift:
            logits, drift = forward_with_memory_drift(model, batch.tokens, args.eval_episode)
            drift_values.append(drift.item())
        else:
            logits = model(batch.tokens)
        token_loss.append(F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten()).item())
        if batch.answer_positions is not None:
            answers = logits[:, batch.answer_positions]
            expected = batch.targets[:, batch.answer_positions]
            answer_loss.append(F.cross_entropy(answers.flatten(0, 1), expected.flatten()).item())
            matches = answers.argmax(dim=-1) == expected
            groups = {"earlier": batch.earlier_writes, "later": ~batch.earlier_writes}
            if batch.rewritten is not None:
                groups.update(original=~batch.rewritten, rewritten=batch.rewritten)
            for label, mask in groups.items():
                correct[label] += (matches & mask).sum().item()
                totals[label] += mask.sum().item()
        if model.architecture in ("delta", "memory_attention"):
            block = model.blocks[0]
            probs = block.mixer.write_probabilities(block.mix_norm(model.embedding(batch.tokens)))
            gate_groups = {"all": probs}
            if batch.write_positions is not None:
                selected = torch.zeros(length, dtype=torch.bool, device=device)
                selected[batch.write_positions] = True
                gate_groups = {"write": probs[:, selected], "elsewhere": probs[:, ~selected]}
            for label, rates in gate_groups.items():
                gates.setdefault(label, []).append(rates.mean().item())
                gate_activity.setdefault(label, []).append(rates.gt(0).float().mean().item())

    loss = statistics.mean(token_loss)
    result = {"length": length, "loss": loss, "perplexity": math.exp(loss)}
    if corpus is not None:
        result["bits_per_byte"] = loss / math.log(2)
    if drift_values:
        result["relative_memory_drift"] = statistics.mean(drift_values)
    if answer_loss:
        result.update(
            answer_loss=statistics.mean(answer_loss),
            recall={label: {"correct": correct[label], "queries": totals[label]} for label in correct},
        )
    if gates:
        result["first_layer_gate"] = {label: statistics.mean(values) for label, values in gates.items()}
        result["first_layer_gate_active_fraction"] = {
            label: statistics.mean(values) for label, values in gate_activity.items()
        }
    return result


@torch.inference_mode()
def evaluate_stream(
    model: CausalLM, length: int, args, seed: int, device: torch.device, *,
    pair_cycle: tuple[tuple[int, int], ...] = (), measure_drift: bool = False,
) -> dict:
    """Test recall across an incrementally generated filler gap."""
    rng = torch.Generator().manual_seed(seed)
    distractor_rng = torch.Generator().manual_seed(seed ^ 0xCA51)
    spec = args.eval_episode
    minimum = 3 * sum(spec) - 1
    batch = make_batch(None, minimum, 1, rng, device, spec, hide_query_answers=True)
    prefix = 3 * (spec[0] + spec[1])
    _, state = model.stream(batch.tokens[:, :prefix], last_only=True)
    before = tuple(layer.memory for layer in state.layers) if measure_drift else ()
    cycle = torch.tensor(pair_cycle) + torch.tensor([0, 64]) if pair_cycle else None
    state_bytes = state.tensor_bytes
    _sync(device)
    start = time.perf_counter()
    filler_length = length - minimum
    key_distractors = 0
    pair_distractors = 0
    for offset in range(0, filler_length, 512):
        steps = min(512, filler_length - offset)
        filler = token_vocab_size() - 4 + torch.randint(4, (1, steps), generator=rng)
        if cycle is not None:
            slots = (offset // 2 + torch.arange(steps // 2)) % len(cycle)
            filler[:, :2 * len(slots)] = cycle[slots].flatten()
            pair_distractors += len(slots)
        elif args.stream_key_noise:
            filler, selected = _with_key_noise(filler, args.stream_key_noise, distractor_rng)
            key_distractors += selected.sum().item()
        elif args.stream_pair_noise:
            filler, selected = inject_key_value_pairs(filler, args.stream_pair_noise, distractor_rng)
            pair_distractors += selected.sum().item()
        _, state = model.stream(filler.to(device), state, last_only=True)
    after = tuple(layer.memory for layer in state.layers) if measure_drift else ()
    outputs, state = model.stream(batch.tokens[:, prefix:], state)
    _sync(device)
    elapsed = time.perf_counter() - start
    if state.position != length or state.tensor_bytes != state_bytes:
        raise RuntimeError("stream context length or state size changed unexpectedly")
    predicted = outputs[:, batch.answer_positions - prefix].argmax(-1)
    matches = predicted.eq(batch.targets[:, batch.answer_positions])
    groups = {
        "earlier": batch.earlier_writes, "later": ~batch.earlier_writes,
        "original": ~batch.rewritten, "rewritten": batch.rewritten,
    }
    result = {
        "length": length,
        "episode_seed": seed,
        "filler_tokens": filler_length,
        "key_distractors": key_distractors,
        "pair_distractors": pair_distractors,
        "state_tensor_bytes": state_bytes,
        "filler_and_query_seconds": elapsed,
        "recall": {
            label: {"correct": (matches & mask).sum().item(), "queries": mask.sum().item()}
            for label, mask in groups.items()
        },
    }
    if measure_drift:
        result["relative_memory_drift"] = torch.stack([
            _relative_memory_drift(initial, final) for initial, final in zip(before, after)
        ]).mean().item()
    return result


def train_one(architecture: str, seed: int, datasets, config: ModelConfig, args, device) -> dict:
    train_corpus, eval_corpus = datasets
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    noise_rng = torch.Generator().manual_seed((seed + 1) ^ 0xCA51)
    model = CausalLM(config, architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    addressed = architecture in ("delta", "memory_attention")
    with torch.no_grad():
        initial_overlap = _address_overlap(model).item() if addressed else None
    measure_drift = args.memory_drift_weight is not None
    baseline = [evaluate(model, eval_corpus, length, args, seed + 2, device, measure_drift=measure_drift)
                for length in args.eval_lengths]
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(args.steps):
        if step == args.warmup:
            _sync(device)
            start = time.perf_counter()
        batch = make_batch(train_corpus, args.length, args.batch_size, rng, device,
                           args.train_episode, args.hide_query_answers, args.recall_key_noise, noise_rng,
                           pair_noise=args.recall_pair_noise)
        optimizer.zero_grad(set_to_none=True)
        if measure_drift:
            logits, drift = forward_with_memory_drift(model, batch.tokens, args.train_episode)
        else:
            logits = model(batch.tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        if batch.answer_positions is not None:
            answer_logits = logits[:, batch.answer_positions]
            answer_targets = batch.targets[:, batch.answer_positions]
            query_loss = F.cross_entropy(answer_logits.flatten(0, 1), answer_targets.flatten())
            loss = (1 - args.query_loss_weight) * loss + args.query_loss_weight * query_loss
        if args.address_separation_weight:
            loss = loss + args.address_separation_weight * _address_overlap(model)
        if args.memory_drift_weight:
            loss = loss + args.memory_drift_weight * drift
        if args.gap_write_rate_weight:
            loss = loss + args.gap_write_rate_weight * gap_write_rate(model, batch.tokens, args.train_episode)
        if args.write_context_margin_weight:
            loss = loss + args.write_context_margin_weight * write_context_margin_loss(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    _sync(device)
    elapsed = time.perf_counter() - start
    training_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    with torch.no_grad():
        final_overlap = _address_overlap(model).item() if addressed else None
    metrics = [evaluate(model, eval_corpus, length, args, seed + 2, device, measure_drift=measure_drift)
               for length in args.eval_lengths]
    checkpoint = None
    if args.checkpoint_dir is not None:
        checkpoint = args.checkpoint_dir / f"{architecture}-seed{seed}.pt"
        with checkpoint.open("xb") as target:
            save_checkpoint(model, target)
    return {
        "architecture": architecture,
        "seed": seed,
        "parameters": parameter_count,
        "training_tokens": args.steps * args.batch_size * args.length,
        "train_tokens_per_second": (args.steps - args.warmup) * args.batch_size * args.length / elapsed,
        "timed_seconds": elapsed,
        "cuda_peak_allocated_bytes": training_peak,
        "address_overlap_initial": initial_overlap,
        "address_overlap_final": final_overlap,
        "checkpoint": checkpoint,
        "initial_eval": baseline,
        "eval": metrics,
        "stream_eval": [
            evaluate_stream(model, length, args, seed + 3 + 1009 * repeat, device)
            for length in args.stream_eval_lengths
            for repeat in range(args.stream_eval_repeats)
        ] if architecture in ("reflex", "delta") else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, help="Normalize CRLF and hold out the final 10%% of bytes")
    parser.add_argument("--eval-text", type=Path, help="Use this separate validation split with --text")
    parser.add_argument("--checkpoint-dir", type=Path, help="Save each trained model to a new checkpoint")
    parser.add_argument("--architectures", nargs="+", choices=("attention", "reflex", "delta", "memory_attention"),
                        default=["attention", "reflex"])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5, help="Optimizer steps excluded from timing")
    parser.add_argument("--eval-batches", type=int, default=12)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--eval-lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, help="Validation batch size, defaults to training batch size")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--local-width", type=int, default=4)
    parser.add_argument("--local-mixer", choices=("static", "gated"), default="static")
    parser.add_argument("--attention-window", type=int, help="Keep this many causal tokens in each attention layer")
    parser.add_argument("--delta-half-life", type=float, help="Half-life of the delta matrix or its fast columns")
    parser.add_argument("--delta-slow-half-life", type=float, help="Use this longer half-life for the remaining columns")
    parser.add_argument("--delta-decay", choices=("tokens", "writes"), default="tokens",
                        help="Count all tokens or only tokens with an active write gate for delta decay")
    parser.add_argument("--address-width", type=int, default=64)
    parser.add_argument("--value-width", type=int, default=16)
    parser.add_argument("--scan-chunk", type=int, default=32)
    parser.add_argument("--write-gate", choices=("sigmoid", "sparse"), default="sigmoid")
    parser.add_argument("--write-gate-bias", type=float, default=-2.0,
                        help="Initial bias of the delta or memory-attention write gate")
    parser.add_argument("--write-gate-combine", choices=("sum", "product"), default="sum",
                        help="Add logits or multiply separate content and context gate rates")
    parser.add_argument("--address-separation-weight", type=float, default=0.0,
                        help="Penalize squared overlap between distinct first-layer token addresses in training")
    parser.add_argument("--memory-drift-weight", type=float,
                        help="Penalize memory changes across the synthetic gap (0 measures drift without a penalty)")
    parser.add_argument("--gap-write-rate-weight", type=float, default=0.0,
                        help="Penalize the mean first-layer write rate in the synthetic distractor gap")
    parser.add_argument("--write-context-margin-weight", type=float, default=0.0,
                        help="Train first-layer context logits to separate the synthetic WRITE marker")
    parser.add_argument("--recall-bindings", type=int, help="Use the controlled token-recall grammar")
    parser.add_argument("--recall-rewrites", type=int, default=0)
    parser.add_argument("--recall-queries", type=int, default=8)
    parser.add_argument("--eval-recall-bindings", type=int)
    parser.add_argument("--eval-recall-rewrites", type=int)
    parser.add_argument("--hide-query-answers", action="store_true",
                        help="Remove earlier query answers from the model input")
    parser.add_argument("--recall-key-noise", type=float, default=0.0,
                        help="Fraction of training and short-evaluation gap replaced by standalone keys")
    parser.add_argument("--recall-pair-noise", type=float, default=0.0,
                        help="Probability of an unmarked key/value pair per training gap pair slot")
    parser.add_argument("--stream-eval-lengths", type=int, nargs="+", default=[],
                        help="Evaluate long distance recall incrementally on fixed-state models")
    parser.add_argument("--stream-eval-repeats", type=int, default=1,
                        help="Independent held-out episodes per training seed and stream length")
    parser.add_argument("--stream-key-noise", type=float, default=0.0,
                        help="Fraction of streaming filler replaced by individual key tokens")
    parser.add_argument("--stream-pair-noise", type=float, default=0.0,
                        help="Probability of an unmarked key/value pair per streaming gap pair slot")
    parser.add_argument("--query-loss-weight", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size

    if not 0 <= args.warmup < args.steps:
        parser.error("warmup must be nonnegative and below steps")
    if min(args.batch_size, args.eval_batch_size, args.eval_batches, args.threads) < 1:
        parser.error("batch sizes, eval-batches and threads must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be positive and finite")
    if not math.isfinite(args.address_separation_weight) or args.address_separation_weight < 0:
        parser.error("address-separation-weight must be finite and nonnegative")
    if args.address_separation_weight and any(
        architecture not in ("delta", "memory_attention") for architecture in args.architectures
    ):
        parser.error("address separation requires delta or memory_attention")
    if not 0 <= args.query_loss_weight <= 1:
        parser.error("query-loss-weight must be within 0..1")
    if args.eval_text and not args.text:
        parser.error("eval-text requires text")
    if args.write_gate != "sigmoid" and "delta" not in args.architectures:
        parser.error("the sparse write gate requires the delta architecture")
    if args.write_gate_combine == "product" and any(
        architecture not in ("delta", "memory_attention") for architecture in args.architectures
    ):
        parser.error("a product write gate requires delta or memory_attention")
    minimum = 1 if args.text else 12
    if not all(minimum <= length <= MAX_CONTEXT for length in [args.length, *args.eval_lengths]):
        parser.error(f"all lengths must be within {minimum}..{MAX_CONTEXT}")
    args.train_episode = args.eval_episode = None
    if args.recall_bindings is not None:
        if args.text:
            parser.error("recall-bindings and text are separate training tasks")
        eval_bindings = args.recall_bindings if args.eval_recall_bindings is None else args.eval_recall_bindings
        eval_rewrites = args.recall_rewrites if args.eval_recall_rewrites is None else args.eval_recall_rewrites
        args.train_episode = (args.recall_bindings, args.recall_rewrites, args.recall_queries)
        args.eval_episode = (eval_bindings, eval_rewrites, min(args.recall_queries, eval_bindings))
        for spec, length in ((args.train_episode, args.length), (args.eval_episode, min(args.eval_lengths))):
            bindings, rewrites, queries = spec
            if not 1 <= queries <= bindings <= 64 or rewrites < 0 or 3 * sum(spec) > length + 1:
                parser.error("recall bindings, rewrites, and queries must fit in the context and 64-key vocabulary")
    elif args.hide_query_answers or args.eval_recall_bindings is not None or args.eval_recall_rewrites is not None:
        parser.error("hiding query answers and eval recall overrides require recall-bindings")
    if args.memory_drift_weight is not None:
        if not math.isfinite(args.memory_drift_weight) or args.memory_drift_weight < 0:
            parser.error("memory-drift-weight must be finite and nonnegative")
        if args.train_episode is None or any(architecture != "delta" for architecture in args.architectures):
            parser.error("memory drift requires delta and recall-bindings")
        if args.length <= 3 * sum(args.train_episode) - 1:
            parser.error("memory drift requires a nonempty training gap")
    if not math.isfinite(args.gap_write_rate_weight) or args.gap_write_rate_weight < 0:
        parser.error("gap-write-rate-weight must be finite and nonnegative")
    if args.gap_write_rate_weight:
        if args.train_episode is None or any(architecture != "delta" for architecture in args.architectures):
            parser.error("gap-write-rate-weight requires delta and recall-bindings")
        start, end = _gap_bounds(args.length, args.train_episode)
        if end <= start:
            parser.error("gap-write-rate-weight requires a nonempty training gap")
    if not math.isfinite(args.write_context_margin_weight) or args.write_context_margin_weight < 0:
        parser.error("write-context-margin-weight must be finite and nonnegative")
    if args.write_context_margin_weight and (
        args.train_episode is None or any(architecture != "delta" for architecture in args.architectures)
        or args.write_gate != "sparse" or args.write_gate_combine != "product"
    ):
        parser.error("write-context-margin-weight requires structured recall with a sparse product delta gate")
    if args.stream_eval_lengths:
        if args.eval_episode is None or not args.hide_query_answers:
            parser.error("stream eval requires recall-bindings and hide-query-answers")
        if not any(architecture in ("reflex", "delta") for architecture in args.architectures):
            parser.error("stream eval requires a fixed-size memory architecture")
        minimum_stream = 3 * sum(args.eval_episode) - 1
        if any(not minimum_stream <= length <= MAX_CONTEXT for length in args.stream_eval_lengths):
            parser.error(f"stream eval lengths must be within {minimum_stream}..{MAX_CONTEXT}")
    if args.stream_eval_repeats < 1 or (args.stream_eval_repeats != 1 and not args.stream_eval_lengths):
        parser.error("stream-eval-repeats must be positive and requires stream eval")
    if not 0 <= args.stream_key_noise <= 1 or (args.stream_key_noise and not args.stream_eval_lengths):
        parser.error("stream-key-noise must be within 0..1 and requires stream eval")
    if not 0 <= args.recall_key_noise <= 1 or (args.recall_key_noise and args.train_episode is None):
        parser.error("recall-key-noise must be within 0..1 and requires recall-bindings")
    if not 0 <= args.recall_pair_noise <= 1 or (args.recall_pair_noise and args.train_episode is None):
        parser.error("recall-pair-noise must be within 0..1 and requires recall-bindings")
    if not 0 <= args.stream_pair_noise <= 1 or (args.stream_pair_noise and not args.stream_eval_lengths):
        parser.error("stream-pair-noise must be within 0..1 and requires stream eval")
    if (args.recall_key_noise and args.recall_pair_noise) or (args.stream_key_noise and args.stream_pair_noise):
        parser.error("choose standalone keys or key/value pairs for each gap")

    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    train_corpus = eval_corpus = None
    corpus = None
    if args.text:
        try:
            content = bytearray(args.text.read_bytes().replace(b"\r\n", b"\n"))
            validation = (bytearray(args.eval_text.read_bytes().replace(b"\r\n", b"\n"))
                          if args.eval_text else None)
        except OSError as error:
            parser.error(f"could not read text split: {error}")
        if validation is not None:
            train_bytes, held_out_bytes = content, validation
            if train_bytes == held_out_bytes:
                parser.error("text and eval-text must contain distinct training and validation data")
        else:
            boundary = len(content) * 9 // 10
            train_bytes, held_out_bytes = content[:boundary], content[boundary:]
        if len(train_bytes) <= args.length or len(held_out_bytes) <= max(args.eval_lengths):
            parser.error("text must provide train and held-out splits longer than their context lengths")
        train_corpus = torch.frombuffer(train_bytes, dtype=torch.uint8).to(torch.long)
        eval_corpus = torch.frombuffer(held_out_bytes, dtype=torch.uint8).to(torch.long)
        corpus = {
            "train_bytes": len(train_bytes),
            "held_out_bytes": len(held_out_bytes),
            "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
            "held_out_sha256": hashlib.sha256(held_out_bytes).hexdigest(),
        }
        if not args.eval_text:
            corpus["sha256"] = hashlib.sha256(content).hexdigest()
    try:
        vocab = 256 if args.text else token_vocab_size(64, 16) if args.train_episode else _VOCAB
        config = ModelConfig(
            vocab, args.width, args.layers, args.heads, local_width=args.local_width, scan_chunk=args.scan_chunk,
            address_width=args.address_width, value_width=args.value_width, write_gate=args.write_gate,
            write_gate_bias=args.write_gate_bias, write_gate_combine=args.write_gate_combine,
            local_mixer=args.local_mixer, attention_window=args.attention_window,
            delta_half_life=args.delta_half_life, delta_decay=args.delta_decay,
            delta_slow_half_life=args.delta_slow_half_life,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.local_mixer == "gated" and any(a not in ("delta", "memory_attention") for a in args.architectures):
        parser.error("the gated local mixer requires delta or memory_attention")
    if args.attention_window is not None and any(a not in ("attention", "memory_attention") for a in args.architectures):
        parser.error("attention-window requires attention or memory_attention")
    if args.delta_half_life is not None and any(a != "delta" for a in args.architectures):
        parser.error("delta-half-life requires the delta architecture")

    if args.checkpoint_dir is not None:
        targets = [
            args.checkpoint_dir / f"{architecture}-seed{seed}.pt"
            for seed in args.seeds for architecture in args.architectures
        ]
        if len(set(targets)) != len(targets) or any(target.exists() for target in targets):
            parser.error("each checkpoint needs a distinct new path")
        try:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(str(error))

    results = [
        train_one(architecture, seed, (train_corpus, eval_corpus), config, args, device)
        for seed in args.seeds for architecture in args.architectures
    ]
    print(json.dumps({
        "torch": str(torch.__version__),
        "device": str(device),
        "workload": "byte-level" if args.text else "token-recall" if args.train_episode else "associative-recall",
        "corpus": corpus,
        "config": vars(args),
        "results": results,
    }, default=str, indent=2))


if __name__ == "__main__":
    main()
