import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from saturn.model import CausalLM, ModelConfig


class KVCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.config = ModelConfig(86, width=16, layers=2, heads=2, max_context=97,
                                  address_width=12, value_width=5)
        self.tokens = torch.randint(86, (2, 97))

    @torch.inference_mode()
    def test_chunked_attention_matches_full_logits_across_positions(self):
        for architecture in ("attention", "memory_attention"):
            with self.subTest(architecture=architecture):
                model = CausalLM(self.config, architecture).eval()
                full = model(self.tokens)
                cache = model.start_cache(97)
                outputs = []
                for chunk in self.tokens.split([1, 31, 6, 1, 16, 41, 1], dim=1):
                    outputs.append(model.stream_cached(chunk, cache))
                self.assertEqual(cache.position, 97)
                self.assertEqual(cache.live_tensor_bytes, cache.tensor_bytes)
                torch.testing.assert_close(torch.cat(outputs, dim=1), full, rtol=1e-5, atol=1e-6)

    def test_preallocation_shares_storage_and_matches_live_size(self):
        model = CausalLM(self.config, "attention").eval()
        cache = model.start_cache(25)
        self.assertEqual(cache.tensor_bytes, 0)
        model.stream_cached(self.tokens[:, :8], cache)
        reserved = 2 * 2 * 25 * 16 * 2 * 4
        self.assertEqual(cache.tensor_bytes, reserved)
        self.assertEqual(cache.live_tensor_bytes, reserved * 8 // 25)
        pointers = tuple(layer.keys.data_ptr() for layer in cache._layers)
        model.stream_cached(self.tokens[:, 8:10], cache)
        self.assertEqual(tuple(layer.keys.data_ptr() for layer in cache._layers), pointers)

    def test_invalid_continuation_leaves_prior_history_intact(self):
        model = CausalLM(self.config, "memory_attention").eval()
        cache = model.start_cache(8)
        model.stream_cached(self.tokens[:, :4], cache)
        for tokens in (self.tokens[:, 4:9], self.tokens[:1, 4:8]):
            with self.assertRaises(ValueError):
                model.stream_cached(tokens, cache)
            self.assertEqual(cache.position, 4)
        with self.assertRaisesRegex(ValueError, "different model"):
            CausalLM(self.config, "memory_attention").stream_cached(self.tokens[:, 4:8], cache)
        after = model.stream_cached(self.tokens[:, 4:8], cache)
        with torch.inference_mode():
            torch.testing.assert_close(after, model(self.tokens[:, :8])[:, 4:8])

    def test_failed_layer_can_retry_without_advancing_cursor_or_histories(self):
        model = CausalLM(self.config, "memory_attention").eval()
        cache = model.start_cache(10)
        model.stream_cached(self.tokens[:, :4], cache)
        prior = tuple(layer.history for layer in cache._layers)
        with patch.object(model.blocks[1], "forward_cached", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                model.stream_cached(self.tokens[:, 4:10], cache)
        self.assertEqual(cache.position, 4)
        self.assertTrue(all(layer.history is previous for layer, previous in zip(cache._layers, prior)))
        after = model.stream_cached(self.tokens[:, 4:10], cache)
        with torch.inference_mode():
            torch.testing.assert_close(after, model(self.tokens[:, :10])[:, 4:10])

    @torch.inference_mode()
    def test_compact_values_match_logits_and_omit_padding_from_storage(self):
        model = CausalLM(self.config, "memory_attention").eval()
        normal, compact = model.start_cache(97), model.start_cache(97, compact_values=True)
        for chunk in self.tokens.split([37, 1, 58, 1], dim=1):
            reference = model.stream_cached(chunk, normal)
            actual = model.stream_cached(chunk, compact)
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
        removed = 2 * 2 * 97 * (13 - 5) * 4
        self.assertEqual(compact.tensor_bytes, normal.tensor_bytes - removed)

    @torch.inference_mode()
    def test_product_gate_attention_cache_matches_complete_prefix(self):
        config = replace(self.config, write_gate_combine="product")
        model = CausalLM(config, "memory_attention").eval()
        cache = model.start_cache(97, compact_values=True)
        left = model.stream_cached(self.tokens[:, :56], cache)
        right = model.stream_cached(self.tokens[:, 56:], cache)
        torch.testing.assert_close(torch.cat((left, right), dim=1), model(self.tokens), rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def test_last_logit_option_preserves_cache_and_generation(self):
        for architecture in ("attention", "memory_attention"):
            model = CausalLM(self.config, architecture).eval()
            full, last = model.start_cache(97), model.start_cache(97)
            expected = model.stream_cached(self.tokens[:, :-1], full)
            actual = model.stream_cached(self.tokens[:, :-1], last, last_only=True)
            torch.testing.assert_close(actual, expected[:, -1:])
            torch.testing.assert_close(model.stream_cached(self.tokens[:, -1:], last),
                                       model.stream_cached(self.tokens[:, -1:], full))
