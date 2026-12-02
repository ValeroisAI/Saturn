import unittest

import torch
from torch.nn import functional as F

from saturn.associative import (
    AssociativeRecall, delta_read_grouped, delta_read_packed, delta_read_write, delta_scan,
    delta_scan_with_snapshots, delta_write,
)
from saturn.recall_benchmark import evaluate_long_stream


class AssociativeTests(unittest.TestCase):
    def test_decayed_scan_and_snapshots_match_token_updates_and_gradients(self):
        rng = torch.Generator().manual_seed(19)
        chunk = 8
        cases = ((1, 1.0, False), (7, 32.0, False), (19, 1.0, False), (27, 256.0, False), (37, 1.0, False),
                 (1, 7.0, True), (19, 1.0, True), (27, 32.0, True), (37, 1.0, True),
                 (1, (1.0, 64.0), True), (7, (1.0, 64.0), False), (27, (1.0, 64.0), True),
                 (37, (1.0, 64.0), False), (37, (1.0, 64.0), True))
        for steps, half_life, decay_on_write in cases:
            with self.subTest(steps=steps, half_life=half_life, decay_on_write=decay_on_write):
                def draw(*shape):
                    return torch.randn(*shape, generator=rng, dtype=torch.float64)

                inputs = (draw(2, 5, 3), F.normalize(draw(2, steps, 5), dim=-1),
                          draw(2, steps, 3), draw(2, steps, 5), draw(2, steps).sigmoid())
                inputs[-1][:, 1::3] = 0
                inputs[-1][0, 0] = 0
                for tensor in inputs:
                    tensor.requires_grad_()
                state, keys, values, queries, rates = inputs
                # The odd-width test matrix gives one column to the fast band and two to the slow band.
                if isinstance(half_life, tuple):
                    fast, slow = half_life
                    retention = rates.new_tensor([2 ** (-1 / fast), 2 ** (-1 / slow), 2 ** (-1 / slow)])
                else:
                    retention = rates.new_tensor(2 ** (-1 / half_life))
                reads, states = [], []
                for i in range(steps):
                    key = keys[:, i:i + 1]
                    decay = torch.where(rates[:, i, None, None] > 0, retention, 1) if decay_on_write else retention
                    state = state * decay
                    change = rates[:, i, None, None] * (values[:, i:i + 1] - key @ state)
                    state = state + key.transpose(-1, -2) @ change
                    reads.append(queries[:, i:i + 1] @ state)
                    states.append(state)
                expected = (torch.cat(reads, dim=1), states[-1])
                output, final = delta_scan(*inputs, chunk, half_life=half_life, decay_on_write=decay_on_write)
                torch.testing.assert_close(output, expected[0])
                torch.testing.assert_close(final, expected[1])
                positions = tuple(range(1, steps + 1))
                captured_output, captured = delta_scan_with_snapshots(
                    *inputs, chunk, positions, half_life=half_life,
                    decay_on_write=decay_on_write,
                )
                torch.testing.assert_close(captured_output, expected[0])
                for actual, reference in zip(captured, states):
                    torch.testing.assert_close(actual, reference)
                actual_loss = sum(t.square().sum() for t in (output, final, captured_output, *captured))
                expected_loss = sum(t.square().sum() for t in (*expected, expected[0], *states))
                for actual, reference in zip(torch.autograd.grad(actual_loss, inputs),
                                             torch.autograd.grad(expected_loss, inputs)):
                    torch.testing.assert_close(actual, reference)

    def test_grouped_writes_preserve_reads_at_boundaries_and_final_state(self):
        rng = torch.Generator().manual_seed(19)
        state = torch.randn(1, 8, 4, generator=rng)
        keys = F.normalize(torch.randn(1, 257, 8, generator=rng), dim=-1)
        queries = F.normalize(torch.randn(1, 257, 8, generator=rng), dim=-1)
        values = torch.randn(1, 257, 4, generator=rng)
        positions = torch.tensor([4, 5, 6, 7, 19, 120, 121, 122, 253, 254, 256])
        rates = torch.zeros(1, 257)
        rates[:, positions] = torch.rand(1, len(positions), generator=rng)
        for half_life in (None, 4.0, (1.0, 64.0)):
            expected, final = delta_scan(state, keys, values, queries, rates, chunk=8,
                                         half_life=half_life, decay_on_write=half_life is not None)
            for chunk in (1, 3, 8, 16):
                output, updated = delta_read_grouped(state, keys, values, queries, rates, positions, chunk,
                                                    write_half_life=half_life)
                torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(updated, final, rtol=1e-5, atol=1e-6)

    def test_write_decay_bounds_inverse_scale_for_many_sparse_writes(self):
        rng = torch.Generator().manual_seed(32)
        state = torch.randn(2, 5, 3, generator=rng)
        keys = F.normalize(torch.randn(2, 1001, 5, generator=rng), dim=-1)
        values = torch.randn(2, 1001, 3, generator=rng)
        queries = torch.randn(2, 1001, 5, generator=rng)
        positions = torch.arange(1, 1001, 3)
        rates = torch.zeros(2, 1001)
        rates[:, positions] = 0.7
        rates[0, positions[1::2]] = 0
        expected = delta_scan(state, keys, values, queries, rates, 32, half_life=1, decay_on_write=True)
        wide = delta_scan(state, keys, values, queries, rates, 1024, half_life=1, decay_on_write=True)
        for actual, reference in zip(wide, expected):
            torch.testing.assert_close(actual, reference)
        packed = delta_read_packed(state, keys, values, queries, rates, positions, write_half_life=1)
        for actual, reference in zip(packed, expected):
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)

    def test_batched_delta_scan_matches_ordered_blocks_and_gradients(self):
        rng = torch.Generator().manual_seed(42)
        for steps in (1, 8, 40, 47):
            inputs = (
                torch.randn(2, 7, 4, dtype=torch.float64, generator=rng),
                F.normalize(torch.randn(2, steps, 7, dtype=torch.float64, generator=rng), dim=-1),
                torch.randn(2, steps, 4, dtype=torch.float64, generator=rng),
                F.normalize(torch.randn(2, steps, 7, dtype=torch.float64, generator=rng), dim=-1),
                torch.rand(2, steps, dtype=torch.float64, generator=rng),
            )
            for tensor in inputs:
                tensor.requires_grad_()
            state, keys, values, queries, rates = inputs
            expected = []
            for offset in range(0, steps, 8):
                window = slice(offset, offset + 8)
                output, state = delta_read_write(
                    state, keys[:, window], values[:, window], queries[:, window], rates[:, window],
                )
                expected.append(output)
            expected = (torch.cat(expected, dim=1), state)
            actual = delta_scan(*inputs, chunk=8)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
            grad_actual = torch.autograd.grad(sum(t.square().sum() for t in actual), inputs)
            grad_expected = torch.autograd.grad(sum(t.square().sum() for t in expected), inputs)
            for a, b in zip(grad_actual, grad_expected):
                torch.testing.assert_close(a, b)

    def test_packed_writes_keep_true_causal_positions(self):
        rng = torch.Generator().manual_seed(13)
        state = torch.randn(1, 8, 4, generator=rng)
        queries = F.normalize(torch.randn(1, 75, 8, generator=rng), dim=-1)
        keys = F.normalize(torch.randn(1, 75, 8, generator=rng), dim=-1)
        values = torch.randn(1, 75, 4, generator=rng)
        positions = torch.tensor([0, 11, 29, 32, 66, 74])
        rates = torch.zeros(1, 75)
        rates[:, positions] = 0.7
        packed, final = delta_read_packed(state, keys, values, queries, rates, positions)
        expected, expected_state = delta_read_write(state, keys, values, queries, rates)
        torch.testing.assert_close(packed, expected)
        torch.testing.assert_close(final, expected_state)

    def test_snapshots_match_prefixes_at_block_boundaries_and_padded_tail(self):
        rng = torch.Generator().manual_seed(19)
        state = torch.randn(2, 7, 4, generator=rng)
        keys = F.normalize(torch.randn(2, 19, 7, generator=rng), dim=-1)
        values = torch.randn(2, 19, 4, generator=rng)
        queries = F.normalize(torch.randn(2, 19, 7, generator=rng), dim=-1)
        rates = torch.rand(2, 19, generator=rng)
        for chunk in (1, 8, 32):
            positions = (1, 5, 8, 9, 17, 19)
            reads, snapshots = delta_scan_with_snapshots(
                state, keys, values, queries, rates, chunk, positions,
            )
            expected, _ = delta_scan(state, keys, values, queries, rates, chunk)
            torch.testing.assert_close(reads, expected)
            self.assertEqual(len(snapshots), len(positions))
            for end, snapshot in zip(positions, snapshots):
                _, prefix = delta_scan(state, keys[:, :end], values[:, :end],
                                       queries[:, :end], rates[:, :end], chunk)
                torch.testing.assert_close(snapshot, prefix)

    def test_delta_block_matches_sequential_outputs_and_gradients(self):
        rng = torch.Generator().manual_seed(13)
        keys = F.normalize(torch.randn(2, 9, 5, dtype=torch.float64, generator=rng), dim=-1)
        values = torch.randn(2, 9, 3, dtype=torch.float64, generator=rng)
        initial = torch.randn(2, 5, 3, dtype=torch.float64, generator=rng)
        rates = torch.rand(2, 9, dtype=torch.float64, generator=rng)
        inputs = initial, keys, values, rates
        for tensor in inputs:
            tensor.requires_grad_()
        expected = initial
        for index in range(keys.size(1)):
            key = keys[:, index:index + 1]
            error = values[:, index:index + 1] - key @ expected
            expected = expected + key.transpose(1, 2) @ (rates[:, index, None, None] * error)
        measured = delta_write(*inputs)
        torch.testing.assert_close(measured, expected)
        measured_grads = torch.autograd.grad(measured.square().sum(), inputs)
        expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
        for measured_grad, expected_grad in zip(measured_grads, expected_grads):
            torch.testing.assert_close(measured_grad, expected_grad)

    def test_delta_overwrites_an_exact_address_without_erasing_orthogonal_binding(self):
        keys = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
        values = torch.tensor([[[2.0], [4.0], [8.0]]])
        memory = delta_write(torch.zeros(1, 2, 1), keys, values, torch.ones(1, 3))
        torch.testing.assert_close(memory[0, :, 0], torch.tensor([8.0, 4.0]))

    def test_chunked_write_and_query_match_batched_evaluation(self):
        torch.manual_seed(7)
        key_ids = torch.randint(8, (2, 17))
        value_ids = torch.randint(4, (2, 17))
        query_ids = torch.tensor([[0, 1, 2], [5, 7, 3]])
        for architecture in ("sum", "delta"):
            model = AssociativeRecall(
                architecture, key_count=8, value_count=4, width=12, write_chunk=5, value_width=8,
            )
            memory = model.write(key_ids[:, :9], value_ids[:, :9])
            memory = model.write(key_ids[:, 9:], value_ids[:, 9:], memory)
            self.assertEqual(memory.shape, (2, 12, 8))
            torch.testing.assert_close(model.read(query_ids, memory), model(key_ids, value_ids, query_ids))

    def test_attention_supports_values_larger_than_addresses(self):
        model = AssociativeRecall("attention", key_count=8, value_count=4, width=6, value_width=12)
        logits = model(torch.tensor([[0, 1, 4]]), torch.tensor([[2, 3, 0]]), torch.tensor([[4, 0]]))
        self.assertEqual(logits.shape, (1, 2, 4))
        self.assertTrue(torch.isfinite(logits).all())

    def test_long_stream_oracle_tracks_last_rewrite_and_preserves_early_anchors(self):
        model = AssociativeRecall("delta", key_count=8, value_count=4, width=8)
        with torch.no_grad():
            model.keys.weight.copy_(torch.eye(8))
            model.values.weight.copy_(torch.eye(4, 8))
            model.classify.weight.copy_(torch.eye(4, 8))
            model.classify.bias.zero_()
            model.write_logit.fill_(100)
        result = evaluate_long_stream(model, 4_113, 8, 42, torch.device("cpu"))
        self.assertEqual(result["events"], 4_113)
        self.assertEqual(result["rewrite_events"], 4_097)
        self.assertEqual(result["state_tensor_bytes"], 256)
        self.assertEqual(result["anchors"], {"correct": 2, "queries": 2})
        self.assertEqual(result["hot_region"], {"correct": 6, "queries": 6})
