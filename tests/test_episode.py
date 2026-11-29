from dataclasses import FrozenInstanceError
import unittest

import torch

from saturn.episode import Episode, make_episode


class EpisodeTests(unittest.TestCase):
    def _assert_episode_invariants(
        self,
        ep: Episode,
        batch_size: int,
        bindings: int,
        rewrites: int,
        queries: int,
        key_count: int,
        value_count: int,
    ) -> None:
        total_writes = bindings + rewrites
        expected_shapes = {
            "write_keys": (batch_size, total_writes),
            "write_values": (batch_size, total_writes),
            "query_keys": (batch_size, queries),
            "answers": (batch_size, queries),
            "answer_write_indices": (batch_size, queries),
        }
        for name, shape in expected_shapes.items():
            tensor = getattr(ep, name)
            self.assertEqual(tuple(tensor.shape), shape)
            self.assertEqual(tensor.dtype, torch.int64)
            self.assertEqual(tensor.device.type, "cpu")

        self.assertTrue(((ep.write_keys >= 0) & (ep.write_keys < key_count)).all())
        self.assertTrue(((ep.write_values >= 0) & (ep.write_values < value_count)).all())

        for row in range(batch_size):
            wk = ep.write_keys[row].tolist()
            wv = ep.write_values[row].tolist()
            initial_keys = wk[:bindings]
            self.assertEqual(len(set(initial_keys)), bindings)

            oracle_val: dict[int, int] = {}
            oracle_idx: dict[int, int] = {}
            for pos in range(bindings):
                k, v = wk[pos], wv[pos]
                oracle_val[k] = v
                oracle_idx[k] = pos

            for pos in range(bindings, total_writes):
                k, v = wk[pos], wv[pos]
                self.assertIn(k, oracle_val)
                self.assertNotEqual(v, oracle_val[k])
                oracle_val[k] = v
                oracle_idx[k] = pos

            qk = ep.query_keys[row].tolist()
            ans = ep.answers[row].tolist()
            idx = ep.answer_write_indices[row].tolist()
            self.assertEqual(len(set(qk)), queries)
            for k, a, i in zip(qk, ans, idx):
                self.assertIn(k, oracle_val)
                self.assertEqual(a, oracle_val[k])
                self.assertEqual(i, oracle_idx[k])
                self.assertEqual(wk[i], k)
                self.assertEqual(wv[i], a)

    def test_episode_is_frozen_and_reproducible(self):
        g1 = torch.Generator().manual_seed(1234)
        g2 = torch.Generator().manual_seed(1234)
        g3 = torch.Generator().manual_seed(5678)

        ep1 = make_episode(4, 16, 20, 8, g1, key_count=64, value_count=16)
        ep2 = make_episode(4, 16, 20, 8, g2, key_count=64, value_count=16)
        ep3 = make_episode(4, 16, 20, 8, g3, key_count=64, value_count=16)

        for field in ("write_keys", "write_values", "query_keys", "answers", "answer_write_indices"):
            self.assertTrue(torch.equal(getattr(ep1, field), getattr(ep2, field)))
        self.assertFalse(torch.equal(ep1.write_keys, ep3.write_keys))

        with self.assertRaises(FrozenInstanceError):
            ep1.answers = ep3.answers  # type: ignore[misc]

    def test_bindings_8_32_64_with_rewrites_and_shuffled_queries(self):
        for bindings in (8, 32, 64):
            rng = torch.Generator().manual_seed(100 + bindings)
            queries = bindings if bindings == 64 else bindings // 2
            rewrites = bindings * 2
            ep = make_episode(6, bindings, rewrites, queries, rng, key_count=64, value_count=16)
            self._assert_episode_invariants(ep, 6, bindings, rewrites, queries, 64, 16)

            # Query order should be shuffled rather than matching initial insertion prefix.
            non_prefix = sum(
                not torch.equal(ep.query_keys[row], ep.write_keys[row, :queries])
                for row in range(6)
            )
            self.assertGreater(non_prefix, 0)

    def test_zero_rewrites_and_single_value_when_zero_rewrites(self):
        rng = torch.Generator().manual_seed(77)
        ep = make_episode(4, 12, 0, 12, rng, key_count=32, value_count=8)
        self._assert_episode_invariants(ep, 4, 12, 0, 12, 32, 8)
        self.assertTrue((ep.answer_write_indices < 12).all())

        ep_single_val = make_episode(2, 4, 0, 4, torch.Generator().manual_seed(9), key_count=8, value_count=1)
        self._assert_episode_invariants(ep_single_val, 2, 4, 0, 4, 8, 1)
        self.assertTrue((ep_single_val.answers == 0).all())

    def test_repeated_rewrites_on_single_key_always_change_current_value(self):
        rng = torch.Generator().manual_seed(5)
        ep = make_episode(2, 1, 10, 1, rng, key_count=4, value_count=2)
        self._assert_episode_invariants(ep, 2, 1, 10, 1, 4, 2)
        self.assertTrue((ep.answer_write_indices == 10).all())

    def test_large_rewrite_modulus_keeps_each_ordered_update(self):
        value_count = 2**61
        rng = torch.Generator().manual_seed(32)
        episode = make_episode(2, 1, 12, 1, rng, key_count=4, value_count=value_count)
        reference = torch.Generator().manual_seed(32)
        torch.rand(2, 4, generator=reference, dtype=torch.float64)
        initial = torch.randint(value_count, (2, 1), generator=reference)
        torch.randint(1, (2, 12), generator=reference)
        offsets = torch.randint(1, value_count, (2, 12), generator=reference)
        for row, start, changes in zip(episode.write_values.tolist(), initial.tolist(), offsets.tolist()):
            value = start[0]
            expected = [value]
            for offset in changes:
                value = (value + offset) % value_count
                expected.append(value)
            self.assertEqual(row, expected)

    def test_invalid_arguments_raise_clear_errors(self):
        rng = torch.Generator().manual_seed(1)
        invalid_calls = [
            (0, 4, 2, 2, 64, 16),
            (2, 0, 2, 1, 64, 16),
            (2, 4, -1, 2, 64, 16),
            (2, 4, 2, 0, 64, 16),
            (2, 4, 2, 5, 64, 16),
            (2, 8, 2, 4, 7, 16),
            (2, 4, 0, 2, 64, 0),
            (2, 4, 1, 2, 64, 1),
        ]
        for b, k, r, q, kc, vc in invalid_calls:
            with self.assertRaises(ValueError):
                make_episode(b, k, r, q, rng, key_count=kc, value_count=vc)

        with self.assertRaises(TypeError):
            make_episode(2, 4, 1, 2, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            make_episode(True, 4, 1, 2, rng)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            make_episode(2, 4, False, 2, rng)  # type: ignore[arg-type]
