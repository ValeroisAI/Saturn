"""Serialized token-associative episodes built on top of saturn.episode."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .episode import _require_int, make_episode


@dataclass(frozen=True)
class TokenEpisode:
    """Serialized next-token associative-recall episode and metric masks."""

    tokens: Tensor
    targets: Tensor
    answer_positions: Tensor
    rewritten: Tensor
    write_positions: Tensor
    is_older: Tensor


def token_vocab_size(key_count: int = 64, value_count: int = 16) -> int:
    """Return vocabulary size for keys, values, WRITE, ASK, and 4 filler IDs."""
    key_count = _require_int("key_count", key_count)
    value_count = _require_int("value_count", value_count)
    if key_count < 1 or value_count < 1:
        raise ValueError("key_count and value_count must be positive")
    return key_count + value_count + 6


def make_token_episode(
    length: int,
    batch_size: int,
    bindings: int,
    rewrites: int,
    queries: int,
    rng: torch.Generator,
    *,
    key_count: int = 64,
    value_count: int = 16,
) -> TokenEpisode:
    """Serialize a controlled associative-recall episode into shifted token sequences."""
    length = _require_int("length", length)
    bindings_i = _require_int("bindings", bindings)
    rewrites_i = _require_int("rewrites", rewrites)
    queries_i = _require_int("queries", queries)
    if length < 1:
        raise ValueError("length must be positive")

    total_writes = bindings_i + rewrites_i
    min_length = 3 * (total_writes + queries_i) - 1
    if bindings_i >= 1 and rewrites_i >= 0 and queries_i >= 1 and length < min_length:
        raise ValueError(
            f"length ({length}) must be at least {min_length} for "
            f"{bindings_i} bindings, {rewrites_i} rewrites, and {queries_i} queries"
        )

    episode = make_episode(
        batch_size,
        bindings_i,
        rewrites_i,
        queries_i,
        rng,
        key_count=key_count,
        value_count=value_count,
    )

    write_token = key_count + value_count
    ask_token = write_token + 1
    filler_base = ask_token + 1

    encoded_write_values = key_count + episode.write_values
    encoded_answers = key_count + episode.answers

    prefix = torch.stack(
        (
            torch.full_like(episode.write_keys, write_token),
            episode.write_keys,
            encoded_write_values,
        ),
        dim=-1,
    ).flatten(1)
    suffix = torch.stack(
        (
            torch.full_like(episode.query_keys, ask_token),
            episode.query_keys,
            encoded_answers,
        ),
        dim=-1,
    ).flatten(1)

    fillers = length + 1 - prefix.size(1) - suffix.size(1)
    if fillers > 0:
        noise = filler_base + torch.randint(
            4, (batch_size, fillers), generator=rng, dtype=torch.int64
        )
        sequence = torch.cat((prefix, noise, suffix), dim=1)
    else:
        sequence = torch.cat((prefix, suffix), dim=1)

    tokens = sequence[:, :-1]
    targets = sequence[:, 1:]
    answer_positions = prefix.size(1) + fillers + 1 + 3 * torch.arange(
        queries_i, dtype=torch.int64
    )
    write_positions = 2 + 3 * torch.arange(total_writes, dtype=torch.int64)
    rewritten = episode.answer_write_indices >= bindings_i
    is_older = (2 * episode.answer_write_indices) < total_writes

    return TokenEpisode(
        tokens=tokens,
        targets=targets,
        answer_positions=answer_positions,
        rewritten=rewritten,
        write_positions=write_positions,
        is_older=is_older,
    )
