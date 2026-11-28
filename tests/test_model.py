import unittest

import torch

from saturn.model import MAX_CONTEXT, CausalLM, ModelConfig, _scan
from saturn.train import recall_batch, text_batch


class ScanTests(unittest.TestCase):
    def test_parallel_scan_matches_sequential_values_and_gradients(self):
        rng = torch.Generator().manual_seed(19)
        decay = 0.5 + 0.5 * torch.rand(2, 39, 5, generator=rng, dtype=torch.float64)
        write = torch.randn(2, 39, 5, generator=rng, dtype=torch.float64)
        initial = torch.randn(2, 5, generator=rng, dtype=torch.float64)
        decay.requires_grad_()
        write.requires_grad_()
        initial.requires_grad_()
        state = initial
        steps = []
        for keep, update in zip(decay.unbind(1), write.unbind(1)):
            state = keep * state + update
            steps.append(state)
        reference = torch.stack(steps, dim=1)
        actual = _scan(decay, write, initial, chunk=8)
        torch.testing.assert_close(actual, reference)
        grad_inputs = (decay, write, initial)
        actual_grads = torch.autograd.grad(actual.square().sum(), grad_inputs)
        reference_grads = torch.autograd.grad(reference.square().sum(), grad_inputs)
        for measured, expected in zip(actual_grads, reference_grads):
            torch.testing.assert_close(measured, expected)

    def test_fast_decay_with_float32_backward_stays_finite(self):
        decay = torch.full((1, 97, 3), 0.5, requires_grad=True)
        write = torch.ones_like(decay, requires_grad=True)
        initial = torch.zeros(1, 3, requires_grad=True)
        _scan(decay, write, initial, chunk=32).sum().backward()
        self.assertTrue(all(torch.isfinite(tensor.grad).all() for tensor in (decay, write, initial)))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = ModelConfig(54, width=16, layers=2, heads=2, max_context=65)
        self.tokens = torch.randint(0, 54, (2, 65))

    @torch.inference_mode()
    def test_both_mixers_are_causal(self):
        changed = self.tokens.clone()
        changed[:, 41:] = (changed[:, 41:] + 1) % 54
        for architecture in ("reflex", "attention"):
            with self.subTest(architecture=architecture):
                model = CausalLM(self.config, architecture).eval()
                torch.testing.assert_close(model(self.tokens)[:, :41], model(changed)[:, :41])

    @torch.inference_mode()
    def test_stream_matches_prefix_and_preserves_only_compact_state(self):
        model = CausalLM(self.config, "reflex").eval()
        outputs, state = [], None
        for piece in self.tokens.split([1, 31, 2, 30, 1], dim=1):
            y, state = model.stream(piece, state)
            outputs.append(y)
            self.assertEqual(state.tensor_bytes, 2 * 2 * 16 * 4 * 4)
            for layer in state.layers:
                for tensor in (layer.memory, layer.local):
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())
        torch.testing.assert_close(torch.cat(outputs, dim=1), model(self.tokens))
        self.assertEqual(state.position, 65)
        with self.assertRaisesRegex(ValueError, "65-token context"):
            model.stream(self.tokens[:, :1], state)

    def test_model_has_one_million_token_upper_bound(self):
        self.assertEqual(ModelConfig(54).max_context, 1_000_000)
        with self.assertRaises(ValueError):
            ModelConfig(54, max_context=MAX_CONTEXT + 1)


class TrainingDataTests(unittest.TestCase):
    def test_associative_queries_have_distinct_keys_and_correct_targets(self):
        batch = recall_batch(128, 4, torch.Generator().manual_seed(7))
        for inputs, targets in zip(batch.tokens, batch.targets):
            bindings = {
                int(inputs[index + 1]): int(inputs[index + 2])
                for index in (inputs == 48).nonzero().flatten()
            }
            queries = [int(inputs[position]) for position in batch.answer_positions]
            answers = targets[batch.answer_positions].tolist()
            self.assertEqual(len(set(queries)), len(queries))
            self.assertEqual(answers, [bindings[key] for key in queries])

    def test_text_batch_predicts_next_byte(self):
        batch = text_batch(torch.arange(256), 64, 3, torch.Generator().manual_seed(7))
        torch.testing.assert_close(batch.targets, batch.tokens + 1)
