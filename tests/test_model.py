import math
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from saturn.associative import delta_read_write
from saturn.model import MAX_CONTEXT, CausalLM, LayerState, ModelConfig, StreamState, _scan
from saturn.model_benchmark import score_text
from saturn.train import (
    evaluate_stream, forward_with_memory_drift, gap_write_rate, make_batch,
    mean_squared_address_overlap, recall_batch, text_batch, write_context_margin_loss,
)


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

    def test_delta_block_returns_every_causal_read(self):
        rng = torch.Generator().manual_seed(19)
        state = torch.randn(2, 5, 3, dtype=torch.float64, generator=rng)
        keys = F.normalize(torch.randn(2, 11, 5, dtype=torch.float64, generator=rng), dim=-1)
        queries = F.normalize(torch.randn(2, 11, 5, dtype=torch.float64, generator=rng), dim=-1)
        values = torch.randn(2, 11, 3, dtype=torch.float64, generator=rng)
        rates = torch.rand(2, 11, dtype=torch.float64, generator=rng)
        actual_reads, actual_state = delta_read_write(state, keys, values, queries, rates)
        reads = []
        for index in range(keys.size(1)):
            key = keys[:, index:index + 1]
            error = values[:, index:index + 1] - key @ state
            state = state + key.transpose(-1, -2) @ (rates[:, index, None, None] * error)
            reads.append(queries[:, index:index + 1] @ state)
        torch.testing.assert_close(actual_reads, torch.cat(reads, dim=1))
        torch.testing.assert_close(actual_state, state)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = ModelConfig(54, width=16, layers=2, heads=2, max_context=65)
        self.tokens = torch.randint(0, 54, (2, 65))

    @torch.inference_mode()
    def test_teacher_forced_loss_matches_full_next_token_loss(self):
        inputs = self.tokens[:, :-1]
        targets = self.tokens[:, 1:]
        for architecture in ("delta", "memory_attention"):
            model = CausalLM(self.config, architecture).eval()
            expected = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten()).item()
            report = score_text(model, self.tokens, inputs.size(1), chunk=19,
                                compact_values=architecture == "memory_attention")
            self.assertAlmostEqual(report["bits_per_byte"], expected / math.log(2), places=6)
            self.assertEqual(report["total_tokens"], inputs.size(1))
        with self.assertRaisesRegex(ValueError, "one target byte"):
            score_text(model, inputs, inputs.size(1), chunk=19)

    @torch.inference_mode()
    def test_gated_local_blend_starts_static_and_streams_with_same_history(self):
        for width in (2, 4, 5, 8):
            with self.subTest(width=width):
                base = dict(vocab_size=54, width=16, heads=2, layers=2, local_width=width)
                torch.manual_seed(19)
                static = CausalLM(ModelConfig(**base), "delta").eval()
                torch.manual_seed(19)
                gated = CausalLM(ModelConfig(**base, local_mixer="gated"), "delta").eval()
                static_logits, static_state = static.stream(self.tokens)
                torch.testing.assert_close(gated(self.tokens), static_logits)
                for block in gated.blocks:
                    block.mixer.local_gate_weight.fill_(0.5)
                expected = gated(self.tokens)
                self.assertFalse(torch.allclose(expected, static_logits))
                values, state = [], None
                for tokens in self.tokens.split((1, 29, 1, 34), dim=1):
                    logits, state = gated.stream(tokens, state)
                    values.append(logits)
                torch.testing.assert_close(torch.cat(values, dim=1), expected, rtol=1e-5, atol=1e-6)
                self.assertEqual(state.tensor_bytes, static_state.tensor_bytes)

    def test_gated_local_blend_learns_and_supports_cached_attention(self):
        config = ModelConfig(54, width=16, heads=2, layers=1, local_width=5, local_mixer="gated")
        model = CausalLM(config, "memory_attention")
        gate = model.blocks[0].mixer.local_gate_weight
        grad, = torch.autograd.grad(model(self.tokens).square().mean(), gate)
        self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        model.eval()
        with torch.inference_mode():
            gate.copy_(grad * 10)
            cache = model.start_cache(self.tokens.size(1), compact_values=True)
            first = model.stream_cached(self.tokens[:, :19], cache)
            rest = model.stream_cached(self.tokens[:, 19:], cache)
            torch.testing.assert_close(torch.cat((first, rest), dim=1), model(self.tokens))

    @torch.inference_mode()
    def test_both_mixers_are_causal(self):
        changed = self.tokens.clone()
        changed[:, 41:] = (changed[:, 41:] + 1) % 54
        for architecture in ("reflex", "attention", "delta", "memory_attention"):
            with self.subTest(architecture=architecture):
                model = CausalLM(self.config, architecture).eval()
                torch.testing.assert_close(model(self.tokens)[:, :41], model(changed)[:, :41])
                torch.testing.assert_close(model(self.tokens)[:, :41], model(self.tokens[:, :41]))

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

    @torch.inference_mode()
    def test_delta_stream_matches_full_prefix_and_keeps_rectangular_storage(self):
        model = CausalLM(self.config, "delta").eval()
        pieces, state = [], None
        for part in self.tokens.split([2, 5, 32, 1, 25], dim=1):
            output, state = model.stream(part, state)
            pieces.append(output)
            for layer in state.layers:
                self.assertEqual(layer.memory.shape, (2, 64, 16))
                self.assertEqual(layer.local.shape, (2, 16, 3))
                for tensor in (layer.memory, layer.local):
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())
        self.assertEqual(state.position, 65)
        torch.testing.assert_close(torch.cat(pieces, dim=1), model(self.tokens), rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def test_delta_half_life_distinguishes_tokens_and_writes_in_idle_spans(self):
        for decay, retention in (("tokens", 0.5), ("writes", 1)):
            config = ModelConfig(54, width=16, layers=1, heads=2, max_context=65,
                                 address_width=8, value_width=4, write_gate="sparse",
                                 write_gate_bias=-1, delta_half_life=12, delta_decay=decay)
            model = CausalLM(config, "delta").eval()
            tokens = self.tokens[:1]
            prefix, state = model.stream(tokens[:, :5])
            step, state = model.stream(tokens[:, 5:6], state)
            chunk, updated = model.stream(tokens[:, 6:52], state)
            torch.testing.assert_close(torch.cat((prefix, step, chunk), dim=1), model(tokens[:, :52]),
                                       rtol=1e-5, atol=1e-6)
            model.blocks[0].mixer.write_token.bias.fill_(-20)
            original = updated.layers[0].memory
            self.assertGreater(original.abs().sum().item(), 0)
            _, aged = model.stream(tokens[:, 52:64], updated)
            torch.testing.assert_close(aged.layers[0].memory, original * retention)
            self.assertEqual(aged.tensor_bytes, updated.tensor_bytes)

    def test_slow_half_life_is_optional_and_stricter_than_the_fast_clock(self):
        config = ModelConfig(54, width=16, heads=2, value_width=5, delta_half_life=4,
                             delta_slow_half_life=9)
        self.assertEqual(config.delta_half_life, 4)
        self.assertEqual(config.delta_slow_half_life, 9)
        self.assertIsNone(ModelConfig(54).delta_slow_half_life)
        for decay in ("tokens", "writes"):
            built = ModelConfig(54, width=16, heads=2, value_width=2, delta_half_life=1,
                                delta_slow_half_life=1.5, delta_decay=decay)
            self.assertGreater(built.delta_slow_half_life, built.delta_half_life)
        rejected = (
            dict(delta_slow_half_life=9),
            dict(delta_half_life=4, delta_slow_half_life=4),
            dict(delta_half_life=8, delta_slow_half_life=4),
            dict(delta_half_life=4, delta_slow_half_life=float("inf")),
            dict(delta_half_life=4, delta_slow_half_life=float("nan")),
        )
        for kwargs in rejected:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "greater than delta_half_life"):
                    ModelConfig(54, width=16, heads=2, **kwargs)
        with self.assertRaisesRegex(ValueError, "at least two value columns"):
            ModelConfig(54, width=16, heads=2, value_width=1, delta_half_life=4, delta_slow_half_life=9)
        for architecture in ("reflex", "attention", "memory_attention"):
            with self.subTest(architecture=architecture):
                with self.assertRaisesRegex(ValueError, "delta architecture"):
                    CausalLM(ModelConfig(54, width=16, heads=2, delta_half_life=4,
                                         delta_slow_half_life=9), architecture)

    @torch.inference_mode()
    def test_dual_half_life_splits_value_columns_and_streams_unevenly(self):
        tokens = self.tokens[:1]
        fast, slow = 4.0, 16.0
        for decay in ("tokens", "writes"):
            for value_width in (2, 5):
                with self.subTest(decay=decay, value_width=value_width):
                    common = dict(
                        vocab_size=54, width=16, layers=1, heads=2, max_context=65,
                        address_width=8, value_width=value_width, scan_chunk=4,
                        write_gate="sparse", write_gate_bias=-1.0,
                        delta_half_life=fast, delta_decay=decay,
                    )
                    torch.manual_seed(19)
                    model = CausalLM(ModelConfig(**common, delta_slow_half_life=slow), "delta").eval()
                    torch.manual_seed(19)
                    scalar = CausalLM(ModelConfig(**common), "delta").eval()
                    dual_shapes = [(name, tuple(tensor.shape)) for name, tensor in model.state_dict().items()]
                    scalar_shapes = [(name, tuple(tensor.shape)) for name, tensor in scalar.state_dict().items()]
                    self.assertEqual(dual_shapes, scalar_shapes)

                    one = tokens[:, :1]
                    torch.testing.assert_close(model.stream(one)[0], model(one))
                    pieces, state = [], None
                    for part in tokens.split((1, 1, 6, 1, 15, 3, 1, 37), dim=1):
                        logits, state = model.stream(part, state)
                        pieces.append(logits)
                    torch.testing.assert_close(torch.cat(pieces, dim=1), model(tokens), rtol=1e-5, atol=1e-6)
                    _, scalar_state = scalar.stream(tokens)
                    memory = state.layers[0].memory
                    self.assertEqual(memory.shape, (1, 8, value_width))
                    self.assertEqual(memory.shape, scalar_state.layers[0].memory.shape)
                    self.assertEqual(state.tensor_bytes, scalar_state.tensor_bytes)

                    _, probe = model.stream(tokens[:, :17])
                    mixer = model.blocks[0].mixer
                    mixer.write_token.bias.fill_(-20)
                    original = probe.layers[0].memory.clone()
                    fast_width = value_width // 2
                    self.assertGreater(original[..., :fast_width].abs().sum().item(), 0)
                    self.assertGreater(original[..., fast_width:].abs().sum().item(), 0)
                    for steps in (1, 12):
                        _, aged = model.stream(tokens[:, :steps], probe)
                        kept = aged.layers[0].memory
                        if decay == "tokens":
                            fast_keep = torch.exp2(-original.new_tensor(steps / fast))
                            slow_keep = torch.exp2(-original.new_tensor(steps / slow))
                            torch.testing.assert_close(kept[..., :fast_width], original[..., :fast_width] * fast_keep)
                            torch.testing.assert_close(kept[..., fast_width:], original[..., fast_width:] * slow_keep)
                        else:
                            torch.testing.assert_close(kept, original)

                    column = torch.arange(1, 9, dtype=original.dtype).view(1, 8, 1)
                    filled = column.expand(1, 8, value_width).contiguous()
                    mixer.value.weight.zero_()
                    mixer.write_token.weight.zero_()
                    mixer.write_context.weight.zero_()
                    mixer.write_token.bias.fill_(20)
                    for steps in (1, 9):
                        held = StreamState(probe.position, (LayerState(filled.clone(), probe.layers[0].local),))
                        _, written = model.stream(tokens[:, :steps], held)
                        updated = written.layers[0].memory
                        scale = torch.exp2(-updated.new_tensor(steps * (1 / fast - 1 / slow)))
                        slow_columns = updated[..., fast_width:]
                        fast_columns = updated[..., :fast_width]
                        self.assertGreater(slow_columns.abs().sum().item(), 0)
                        reference = slow_columns[..., :1] * scale
                        torch.testing.assert_close(slow_columns, slow_columns[..., :1].expand_as(slow_columns))
                        torch.testing.assert_close(fast_columns, reference.expand_as(fast_columns))

    @torch.inference_mode()
    def test_recurrent_last_logit_matches_full_prefill(self):
        for architecture in ("reflex", "delta"):
            model = CausalLM(self.config, architecture).eval()
            full, full_state = model.stream(self.tokens[:, :-1])
            last, last_state = model.stream(self.tokens[:, :-1], last_only=True)
            torch.testing.assert_close(last, full[:, -1:])
            torch.testing.assert_close(model.stream(self.tokens[:, -1:], last_state)[0],
                                       model.stream(self.tokens[:, -1:], full_state)[0])

    def test_sparse_gate_zero_write_fast_path_matches_dense_causal_math(self):
        config = ModelConfig(54, width=16, layers=1, heads=2, write_gate="sparse")
        model = CausalLM(config, "delta").eval()
        mixer = model.blocks[0].mixer
        rates = mixer._rates(torch.tensor([-10.0, -2.0, 10.0]))
        self.assertEqual(rates[0].item(), 0.0)
        self.assertGreater(rates[1].item(), 0.0)
        self.assertEqual(rates[2].item(), 1.0)
        with torch.no_grad():
            _, state = model.stream(self.tokens[:, :32])
            mixer.write_token.bias.fill_(-15)
            fast, fast_state = model.stream(self.tokens[:, 32:], state)
        dense, dense_state = model.stream(self.tokens[:, 32:], state)
        self.assertIs(fast_state.layers[0].memory, state.layers[0].memory)
        torch.testing.assert_close(fast, dense)
        torch.testing.assert_close(dense_state.layers[0].memory, fast_state.layers[0].memory)

    def test_write_gate_initial_bias_controls_opening(self):
        config = ModelConfig(54, width=16, layers=1, heads=2, write_gate="sparse", write_gate_bias=-1.0)
        mixer = CausalLM(config, "delta").blocks[0].mixer
        self.assertEqual(mixer.write_token.bias.item(), -1.0)
        with self.assertRaisesRegex(ValueError, "representable"):
            ModelConfig(54, write_gate_bias=float("nan"))

    def test_product_gate_matches_initial_rate_and_either_factor_can_close(self):
        for mode in ("sigmoid", "sparse"):
            for bias in (-2.0, -1.0):
                config = dict(width=16, layers=1, heads=2, write_gate=mode, write_gate_bias=bias)
                combined = CausalLM(ModelConfig(54, **config), "delta").blocks[0].mixer
                product = CausalLM(ModelConfig(54, **config, write_gate_combine="product"), "delta").blocks[0].mixer
                features = torch.randn(2, 5, 16)
                torch.testing.assert_close(product.write_probabilities(features),
                                           combined.write_probabilities(features))
        rates = product._rates(torch.tensor([[12.0, -12.0], [-12.0, 12.0], [12.0, 12.0]]))
        torch.testing.assert_close(rates, torch.tensor([0.0, 0.0, 1.0]))

    @torch.inference_mode()
    def test_product_delta_stream_matches_complete_prefix(self):
        model = CausalLM(ModelConfig(54, width=16, layers=1, heads=2, write_gate="sparse",
                                     write_gate_combine="product"), "delta").eval()
        prefix, state = model.stream(self.tokens[:, :19])
        suffix, _ = model.stream(self.tokens[:, 19:], state)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), model(self.tokens))


class TrainingDataTests(unittest.TestCase):
    def test_context_margin_requires_both_marker_and_unmarked_separation(self):
        config = ModelConfig(86, width=16, layers=1, heads=2, write_gate="sparse",
                             write_gate_combine="product")
        model = CausalLM(config, "delta")
        mixer = model.blocks[0].mixer
        with torch.no_grad():
            model.embedding.weight.zero_()
            model.embedding.weight[:, 0] = -1
            mixer.write_token.bias.zero_()
            mixer.write_context.weight.zero_()
            mixer.write_context.weight[:, 0] = 1
        self.assertGreater(write_context_margin_loss(model).item(), 5)
        with torch.no_grad():
            model.embedding.weight[80, 0] = 1
        self.assertEqual(write_context_margin_loss(model).item(), 0)
        with torch.no_grad():
            model.embedding.weight[17, 0] = 1
        loss = write_context_margin_loss(model)
        self.assertGreater(loss.item(), 5)
        loss.backward()
        self.assertGreater(mixer.write_context.weight.grad[0, 0].item(), 0)

    def test_gap_write_penalty_keeps_two_token_context(self):
        torch.manual_seed(7)
        model = CausalLM(ModelConfig(86, width=16, layers=1, heads=2), "delta").double()
        episode = (4, 2, 3)
        block = model.blocks[0]
        for length in (27, 50):
            batch = make_batch(None, length, 2, torch.Generator().manual_seed(19),
                               torch.device("cpu"), episode, pair_noise=0.25)
            x = block.mix_norm(model.embedding(batch.tokens))
            expected = block.mixer.write_probabilities(x)[:, 18:length - 8].mean()
            actual = gap_write_rate(model, batch.tokens, episode)
            torch.testing.assert_close(actual, expected)
            parameter = block.mixer.write_context.weight
            grad, = torch.autograd.grad(actual, parameter)
            reference, = torch.autograd.grad(expected, parameter)
            torch.testing.assert_close(grad, reference)

    def test_memory_drift_matches_segmented_stream_and_gradients(self):
        torch.manual_seed(42)
        config = ModelConfig(86, width=16, layers=2, heads=2, write_gate="sparse",
                             write_gate_bias=-1, write_gate_combine="product")
        model = CausalLM(config, "delta").double().train()
        episode = (8, 3, 5)
        batch = make_batch(None, 79, 2, torch.Generator().manual_seed(7), torch.device("cpu"), episode)
        logits, drift = forward_with_memory_drift(model, batch.tokens, episode)
        torch.testing.assert_close(logits, model(batch.tokens))
        prefix, before = model.stream(batch.tokens[:, :33])
        gap, after = model.stream(batch.tokens[:, 33:65], before)
        suffix, _ = model.stream(batch.tokens[:, 65:], after)
        segmented_logits = torch.cat((prefix, gap, suffix), dim=1)
        segmented_drift = torch.stack([
            (end.memory - start.memory).square().sum(dim=(-2, -1))
            / (1 + start.memory.detach().square().sum(dim=(-2, -1)))
            for start, end in zip(before.layers, after.layers)
        ]).mean()
        torch.testing.assert_close(logits, segmented_logits)
        torch.testing.assert_close(drift, segmented_drift)
        self.assertGreater(drift.item(), 0)
        parameters = tuple(model.parameters())
        actual = torch.autograd.grad(logits.square().mean() + 0.3 * drift, parameters)
        expected = torch.autograd.grad(segmented_logits.square().mean() + 0.3 * segmented_drift, parameters)
        for grad, reference in zip(actual, expected):
            torch.testing.assert_close(grad, reference)

    def test_gapless_episode_has_zero_memory_drift(self):
        model = CausalLM(ModelConfig(86, width=16, layers=1, heads=2), "delta")
        episode = (4, 2, 3)
        length = 3 * sum(episode) - 1
        batch = make_batch(None, length, 2, torch.Generator().manual_seed(7), torch.device("cpu"), episode)
        logits, drift = forward_with_memory_drift(model, batch.tokens, episode)
        torch.testing.assert_close(logits, model(batch.tokens))
        self.assertEqual(drift.item(), 0.0)

    def test_address_overlap_matches_pairwise_formula_and_gradient(self):
        torch.manual_seed(5)
        for count, width in ((9, 4), (4, 9)):
            addresses = torch.randn(count, width, dtype=torch.float64)
            addresses[0].zero_()
            addresses = F.normalize(addresses, dim=-1).requires_grad_()
            gram = addresses @ addresses.transpose(0, 1)
            mask = ~torch.eye(count, dtype=torch.bool)
            expected = gram[mask].square().mean()
            actual = mean_squared_address_overlap(addresses)
            torch.testing.assert_close(actual, expected)
            actual_grad, = torch.autograd.grad(actual, addresses)
            expected_grad, = torch.autograd.grad(expected, addresses)
            torch.testing.assert_close(actual_grad, expected_grad)
        self.assertEqual(mean_squared_address_overlap(torch.ones(1, 4)).item(), 0.0)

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

    def test_query_answers_can_be_excluded_from_inputs(self):
        def batch(masked):
            return make_batch(None, 64, 2, torch.Generator().manual_seed(7), torch.device("cpu"),
                              (8, 2, 6), masked)
        original, masked = batch(False), batch(True)
        torch.testing.assert_close(original.targets, masked.targets)
        differences = (original.tokens != masked.tokens).nonzero()[:, 1]
        self.assertEqual(sorted(set(differences.tolist())), (original.answer_positions[:-1] + 1).tolist())

    def test_key_noise_changes_only_the_gap_and_keeps_next_token_targets_aligned(self):
        def batch(probability):
            rng = torch.Generator().manual_seed(7)
            return make_batch(None, 64, 2, rng, torch.device("cpu"), (8, 2, 6), key_noise=probability)
        original, noisy = batch(0), batch(1)
        start = int(original.write_positions[-1]) + 1
        stop = int(original.answer_positions[0]) - 1
        self.assertTrue((noisy.tokens[:, start:stop] < 64).all())
        torch.testing.assert_close(noisy.tokens[:, :start], original.tokens[:, :start])
        torch.testing.assert_close(noisy.tokens[:, stop:], original.tokens[:, stop:])
        torch.testing.assert_close(noisy.targets[:, : -1], noisy.tokens[:, 1:])
        torch.testing.assert_close(noisy.targets[:, noisy.answer_positions],
                                   original.targets[:, original.answer_positions])

    def test_pair_noise_leaves_write_and_query_records_and_odd_filler_intact(self):
        def batch(probability):
            rng = torch.Generator().manual_seed(7)
            return make_batch(None, 64, 2, rng, torch.device("cpu"), (8, 2, 6), pair_noise=probability)
        original, noisy = batch(0), batch(1)
        start = int(original.write_positions[-1]) + 1
        stop = int(original.answer_positions[0]) - 1
        paired_end = stop - 1
        self.assertTrue((noisy.tokens[:, start:paired_end:2] < 64).all())
        values = noisy.tokens[:, start + 1:paired_end:2]
        self.assertTrue(((values >= 64) & (values < 80)).all())
        torch.testing.assert_close(noisy.tokens[:, :start], original.tokens[:, :start])
        torch.testing.assert_close(noisy.tokens[:, paired_end:], original.tokens[:, paired_end:])
        torch.testing.assert_close(noisy.targets[:, :-1], noisy.tokens[:, 1:])
        torch.testing.assert_close(noisy.targets[:, noisy.answer_positions],
                                   original.targets[:, original.answer_positions])

    def test_stream_recall_scores_match_the_complete_sequence(self):
        torch.manual_seed(42)
        device = torch.device("cpu")
        spec = (4, 2, 3)
        length = 3 * sum(spec) - 1
        model = CausalLM(ModelConfig(86, width=16, layers=1, heads=2, local_width=2), "delta").eval()
        batch = make_batch(None, length, 1, torch.Generator().manual_seed(7), device, spec, True)
        with torch.inference_mode():
            predicted = model(batch.tokens)[:, batch.answer_positions].argmax(-1)
        args = SimpleNamespace(eval_episode=spec, stream_key_noise=0, stream_pair_noise=0)
        result = evaluate_stream(model, length, args, 7, device)
        total = result["recall"]["earlier"]["correct"] + result["recall"]["later"]["correct"]
        self.assertEqual(total, predicted.eq(batch.targets[:, batch.answer_positions]).sum().item())
        self.assertEqual(result["state_tensor_bytes"], (64 * 16 + 16 * 2) * 4)
        args.stream_key_noise = 1
        noisy = evaluate_stream(model, length + 19, args, 7, device)
        self.assertEqual(noisy["key_distractors"], 19)
        args.stream_key_noise, args.stream_pair_noise = 0, 1
        paired = evaluate_stream(model, length + 19, args, 7, device)
        self.assertEqual(paired["pair_distractors"], 9)
        self.assertEqual(paired["key_distractors"], 0)
