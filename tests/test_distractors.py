import unittest

import torch

from saturn.distractors import inject_key_value_pairs


def _filler(batch=3, time=11):
    return torch.full((batch, time), 80, dtype=torch.int64)


class DistractorTests(unittest.TestCase):
    def test_probability_zero_and_one(self):
        filler = _filler()
        noisy, selected = inject_key_value_pairs(filler, 0.0, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(noisy, filler))
        self.assertEqual(selected.shape, (3, 5))
        self.assertFalse(selected.any())
        noisy, selected = inject_key_value_pairs(filler, 1, torch.Generator().manual_seed(1))
        self.assertTrue(selected.all() and selected.dtype == torch.bool)
        self.assertTrue(noisy[:, 0:10:2].lt(64).all())
        self.assertTrue(noisy[:, 1:10:2].ge(64).logical_and(noisy[:, 1:10:2].lt(80)).all())
        self.assertTrue(noisy[:, 10].eq(80).all())

    def test_input_untouched_and_odd_tail_kept(self):
        filler = _filler(2, 7)
        original = filler.clone()
        noisy, selected = inject_key_value_pairs(filler, 1.0, torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(filler, original))
        self.assertIsNot(noisy, filler)
        self.assertEqual(selected.shape, (2, 3))
        self.assertTrue(noisy[:, 6].eq(80).all())

    def test_partial_selection_only_changes_selected_pairs(self):
        filler = _filler(4, 200)
        noisy, selected = inject_key_value_pairs(filler, 0.5, torch.Generator().manual_seed(3))
        changed = noisy.ne(filler).view(4, 100, 2)
        self.assertTrue(torch.equal(changed.any(-1), selected))
        self.assertTrue(torch.equal(changed.all(-1), selected))
        self.assertTrue(0.3 < selected.float().mean() < 0.7)

    def test_deterministic_seed(self):
        a = inject_key_value_pairs(_filler(), 0.5, torch.Generator().manual_seed(9))
        b = inject_key_value_pairs(_filler(), 0.5, torch.Generator().manual_seed(9))
        c = inject_key_value_pairs(_filler(), 0.5, torch.Generator().manual_seed(10))
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[0], c[0]))

    def test_custom_ranges(self):
        noisy, _ = inject_key_value_pairs(
            _filler(2, 40), 1.0, torch.Generator().manual_seed(4), key_count=3, value_count=2)
        self.assertTrue(noisy[:, 0::2].lt(3).all())
        self.assertTrue(noisy[:, 1::2].ge(3).logical_and(noisy[:, 1::2].lt(5)).all())

    def test_short_and_empty_gaps(self):
        rng = torch.Generator().manual_seed(5)
        for time in (0, 1):
            noisy, selected = inject_key_value_pairs(_filler(2, time), 1.0, rng)
            self.assertEqual(noisy.shape, (2, time))
            self.assertEqual(selected.shape, (2, 0))
        noisy, selected = inject_key_value_pairs(_filler(0, 6), 1.0, rng)
        self.assertEqual((noisy.shape, selected.shape), ((0, 6), (0, 3)))
        noisy, selected = inject_key_value_pairs(_filler(1, 2), 1.0, rng)
        self.assertEqual(selected.shape, (1, 1))
        self.assertTrue(noisy[0, 0] < 64 <= noisy[0, 1])

    def test_validation(self):
        rng = torch.Generator()
        good = _filler()
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                inject_key_value_pairs(good, bad, rng)
        for bad in (True, "0.5", None):
            with self.assertRaises(TypeError):
                inject_key_value_pairs(good, bad, rng)
        with self.assertRaises(ValueError):
            inject_key_value_pairs(good[0], 0.5, rng)
        with self.assertRaises(TypeError):
            inject_key_value_pairs(good.int(), 0.5, rng)
        with self.assertRaises(TypeError):
            inject_key_value_pairs(good, 0.5, None)
        with self.assertRaises(ValueError):
            inject_key_value_pairs(good, 0.5, rng, key_count=0)
        with self.assertRaises(TypeError):
            inject_key_value_pairs(good, 0.5, rng, value_count=2.0)


if __name__ == "__main__":
    unittest.main()
