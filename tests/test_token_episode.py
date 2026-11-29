from dataclasses import FrozenInstanceError
import unittest

import torch

from saturn.token_episode import TokenEpisode, make_token_episode, token_vocab_size


class TokenEpisodeTests(unittest.TestCase):
    def _assert_token_episode_invariants(
        self,
        ep: TokenEpisode,
        length: int,
        batch_size: int,
        bindings: int,
        rewrites: int,
        queries: int,
        key_count: int,
        value_count: int,
    ) -> None:
        total_writes = bindings + rewrites
        vocab_size = token_vocab_size(key_count, value_count)
        write_tok = key_count + value_count
        ask_tok = write_tok + 1
        filler_ids = set(range(ask_tok + 1, ask_tok + 5))

        self.assertEqual(tuple(ep.tokens.shape), (batch_size, length))
        self.assertEqual(tuple(ep.targets.shape), (batch_size, length))
        self.assertEqual(tuple(ep.answer_positions.shape), (queries,))
        self.assertEqual(tuple(ep.rewritten.shape), (batch_size, queries))
        self.assertEqual(tuple(ep.write_positions.shape), (total_writes,))
        self.assertEqual(tuple(ep.is_older.shape), (batch_size, queries))

        for tensor in (ep.tokens, ep.targets, ep.answer_positions, ep.write_positions):
            self.assertEqual(tensor.dtype, torch.int64)
            self.assertEqual(tensor.device.type, "cpu")
        for tensor in (ep.rewritten, ep.is_older):
            self.assertEqual(tensor.dtype, torch.bool)
            self.assertEqual(tensor.device.type, "cpu")

        self.assertTrue(((ep.tokens >= 0) & (ep.tokens < vocab_size)).all())
        self.assertTrue(((ep.targets >= 0) & (ep.targets < vocab_size)).all())
        self.assertTrue(torch.equal(ep.tokens[:, 1:], ep.targets[:, :-1]))
        self.assertTrue(
            torch.equal(
                ep.write_positions,
                2 + 3 * torch.arange(total_writes, dtype=torch.int64),
            )
        )

        prefix_len = 3 * total_writes
        first_ask = int(ep.answer_positions[0]) - 1
        self.assertGreaterEqual(first_ask, prefix_len)

        for row in range(batch_size):
            inp = ep.tokens[row]
            tgt = ep.targets[row]

            # Filler gap contains only the 4 filler token IDs.
            if first_ask > prefix_len:
                gap = inp[prefix_len:first_ask].tolist()
                self.assertTrue(set(gap).issubset(filler_ids))

            # Parse writes directly from tokens using write_positions -> VALUE token.
            oracle_val: dict[int, int] = {}
            oracle_idx: dict[int, int] = {}
            for w_idx, val_pos in enumerate(ep.write_positions.tolist()):
                self.assertEqual(int(inp[val_pos - 2]), write_tok)
                k = int(inp[val_pos - 1])
                v = int(inp[val_pos])
                self.assertTrue(0 <= k < key_count)
                self.assertTrue(key_count <= v < key_count + value_count)
                if w_idx < bindings:
                    self.assertNotIn(k, oracle_val)
                else:
                    self.assertIn(k, oracle_val)
                    self.assertNotEqual(v, oracle_val[k])
                oracle_val[k] = v
                oracle_idx[k] = w_idx

            # Parse queries from answer_positions and verify shifted targets & flags.
            seen_query_keys: list[int] = []
            for q_idx, ans_pos in enumerate(ep.answer_positions.tolist()):
                self.assertEqual(int(inp[ans_pos - 1]), ask_tok)
                qk = int(inp[ans_pos])
                ans_tok = int(tgt[ans_pos])
                seen_query_keys.append(qk)
                self.assertIn(qk, oracle_val)
                self.assertEqual(ans_tok, oracle_val[qk])
                latest_idx = oracle_idx[qk]
                self.assertEqual(bool(ep.rewritten[row, q_idx]), latest_idx >= bindings)
                self.assertEqual(bool(ep.is_older[row, q_idx]), 2 * latest_idx < total_writes)

            self.assertEqual(len(set(seen_query_keys)), queries)

    def test_vocab_size_and_reproducibility(self):
        self.assertEqual(token_vocab_size(), 86)
        self.assertEqual(token_vocab_size(32, 8), 46)
        with self.assertRaises(ValueError):
            token_vocab_size(0, 16)
        with self.assertRaises(ValueError):
            token_vocab_size(16, 0)

        ep1 = make_token_episode(160, 4, 16, 16, 8, torch.Generator().manual_seed(42))
        ep2 = make_token_episode(160, 4, 16, 16, 8, torch.Generator().manual_seed(42))
        for field in (
            "tokens",
            "targets",
            "answer_positions",
            "rewritten",
            "write_positions",
            "is_older",
        ):
            self.assertTrue(torch.equal(getattr(ep1, field), getattr(ep2, field)))

        with self.assertRaises(FrozenInstanceError):
            ep1.tokens = ep2.tokens  # type: ignore[misc]

    def test_zero_filler_exact_boundary_and_rewrites(self):
        # 3 * (8 + 12 + 4) - 1 = 71 -> exact zero-filler length.
        ep = make_token_episode(
            71, 6, 8, 12, 4, torch.Generator().manual_seed(7), key_count=32, value_count=8
        )
        self._assert_token_episode_invariants(ep, 71, 6, 8, 12, 4, 32, 8)
        self.assertEqual(int(ep.answer_positions[-1]), 70)
        self.assertTrue(ep.rewritten.any())

        # Mixed case guarantees both rewritten and unrewritten queries exist.
        ep_mix = make_token_episode(128, 3, 16, 4, 16, torch.Generator().manual_seed(13))
        self._assert_token_episode_invariants(ep_mix, 128, 3, 16, 4, 16, 64, 16)
        self.assertTrue(ep_mix.rewritten.any())
        self.assertGreaterEqual(int((~ep_mix.rewritten).sum()), 3 * (16 - 4))

        # Zero rewrites case with filler gap.
        ep_no_rw = make_token_episode(
            96, 4, 12, 0, 6, torch.Generator().manual_seed(11), key_count=24, value_count=6
        )
        self._assert_token_episode_invariants(ep_no_rw, 96, 4, 12, 0, 6, 24, 6)
        self.assertFalse(ep_no_rw.rewritten.any())

    def test_boundary_validation(self):
        rng = torch.Generator().manual_seed(3)
        # Minimum length for (bindings=8, rewrites=4, queries=4) is 3 * 16 - 1 = 47.
        with self.assertRaises(ValueError):
            make_token_episode(46, 2, 8, 4, 4, rng)
        with self.assertRaises(ValueError):
            make_token_episode(0, 2, 8, 4, 4, rng)
        with self.assertRaises(ValueError):
            make_token_episode(64, 2, 8, -1, 4, rng)
        with self.assertRaises(ValueError):
            make_token_episode(64, 2, 8, 4, 9, rng)
        with self.assertRaises(TypeError):
            make_token_episode(True, 2, 8, 4, 4, rng)  # type: ignore[arg-type]
