import dataclasses
import io
from pathlib import Path
import unittest

import torch

from saturn.checkpoint import CHECKPOINT_VERSION, load_checkpoint, save_checkpoint
from saturn.model import CausalLM, ModelConfig


class _NonSeekableStream(io.BytesIO):
    def seekable(self) -> bool:
        return False


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_preserves_parameter_precision(self):
        model = CausalLM(ModelConfig(32, width=16, layers=1, heads=2), "delta").double().eval()
        data = io.BytesIO()
        save_checkpoint(model, data)
        loaded = load_checkpoint(data)
        self.assertEqual(loaded.embedding.weight.dtype, torch.float64)
        tokens = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            torch.testing.assert_close(loaded(tokens), model(tokens))

    def test_bytesio_roundtrip_preserves_weights_outputs_and_sets_eval(self):
        torch.manual_seed(7)
        tokens = torch.randint(0, 48, (2, 16))
        configs = [
            ("reflex", ModelConfig(48, width=16, layers=2, heads=2, max_context=64)),
            ("attention", ModelConfig(48, width=16, layers=2, heads=2, max_context=64)),
            (
                "delta",
                ModelConfig(
                    48, width=16, layers=2, heads=2, max_context=64, write_gate="sparse"
                ),
            ),
            (
                "memory_attention",
                ModelConfig(48, width=16, layers=2, heads=2, max_context=64),
            ),
            (
                "memory_attention",
                ModelConfig(48, width=16, layers=2, heads=2, max_context=64, attention_window=16),
            ),
            (
                "delta",
                ModelConfig(48, width=16, layers=2, heads=2, max_context=64,
                            local_mixer="gated", delta_half_life=32, delta_decay="writes"),
            ),
            (
                "delta",
                ModelConfig(48, width=16, layers=2, heads=2, max_context=64,
                            address_width=8, value_width=5, scan_chunk=8,
                            delta_half_life=4, delta_slow_half_life=16, delta_decay="tokens"),
            ),
            (
                "delta",
                ModelConfig(48, width=16, layers=2, heads=2, max_context=64,
                            address_width=8, value_width=4, write_gate="sparse",
                            delta_half_life=6, delta_slow_half_life=24, delta_decay="writes"),
            ),
        ]
        for architecture, config in configs:
            with self.subTest(architecture=architecture, decay=config.delta_decay,
                              slow=config.delta_slow_half_life):
                model = CausalLM(config, architecture).train()
                buf = io.BytesIO()
                save_checkpoint(model, buf)

                # Load without manual seek first to verify seekable stream rewinding.
                loaded = load_checkpoint(buf, device="cpu")
                self.assertFalse(loaded.training)
                self.assertEqual(loaded.architecture, architecture)
                self.assertEqual(loaded.config, config)

                model.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(loaded(tokens), model(tokens))
                    if architecture in ("reflex", "delta"):
                        y_loaded, s_loaded = loaded.stream(tokens)
                        y_orig, s_orig = model.stream(tokens)
                        torch.testing.assert_close(y_loaded, y_orig)
                        self.assertEqual(s_loaded.position, s_orig.position)

    def test_older_model_config_without_newer_defaults_loads_cleanly(self):
        config = ModelConfig(32, width=16, layers=1, heads=2, max_context=64)
        model = CausalLM(config, "reflex").eval()
        minimal_legacy_config = {
            "vocab_size": 32,
            "width": 16,
            "layers": 1,
            "heads": 2,
            "local_width": 4,
            "scan_chunk": 32,
            "max_context": 64,
        }
        payload = {
            "version": CHECKPOINT_VERSION,
            "architecture": "reflex",
            "config": minimal_legacy_config,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        loaded = load_checkpoint(buf, device="cpu")
        self.assertFalse(loaded.training)
        self.assertEqual(loaded.config, config)

    def test_rejects_future_version_bad_metadata_and_corrupt_shape(self):
        config = ModelConfig(32, width=16, layers=1, heads=2, max_context=64)
        model = CausalLM(config, "reflex").eval()
        base_payload = {
            "version": CHECKPOINT_VERSION,
            "architecture": "reflex",
            "config": dataclasses.asdict(config),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }

        for bad_version in (CHECKPOINT_VERSION + 1, 0, True, "1", None):
            bad = dict(base_payload, version=bad_version)
            buf = io.BytesIO()
            torch.save(bad, buf)
            with self.assertRaises(ValueError):
                load_checkpoint(buf)

        bad_arch = dict(base_payload, architecture="unknown_mixer")
        buf = io.BytesIO()
        torch.save(bad_arch, buf)
        with self.assertRaises(ValueError):
            load_checkpoint(buf)

        bad_cfg_key = dict(
            base_payload,
            config={**base_payload["config"], "future_hyperparam": 123},
        )
        buf = io.BytesIO()
        torch.save(bad_cfg_key, buf)
        with self.assertRaises(ValueError):
            load_checkpoint(buf)

        missing_vocab = dict(
            base_payload,
            config={k: v for k, v in base_payload["config"].items() if k != "vocab_size"},
        )
        buf = io.BytesIO()
        torch.save(missing_vocab, buf)
        with self.assertRaises(ValueError):
            load_checkpoint(buf)

        corrupt_sd = dict(base_payload["state_dict"])
        corrupt_sd["embedding.weight"] = torch.zeros(1, 16)
        buf = io.BytesIO()
        torch.save(dict(base_payload, state_dict=corrupt_sd), buf)
        with self.assertRaises(RuntimeError):
            load_checkpoint(buf)

        missing_key_sd = dict(base_payload["state_dict"])
        missing_key_sd.pop("output_norm.weight")
        buf = io.BytesIO()
        torch.save(dict(base_payload, state_dict=missing_key_sd), buf)
        with self.assertRaises(RuntimeError):
            load_checkpoint(buf)

    def test_validates_streams_and_paths_without_disk_writes(self):
        config = ModelConfig(32, width=16, layers=1, heads=2, max_context=64)
        model = CausalLM(config, "reflex")
        with self.assertRaises(TypeError):
            save_checkpoint(model, _NonSeekableStream())
        with self.assertRaises(TypeError):
            load_checkpoint(_NonSeekableStream())
        with self.assertRaises(TypeError):
            save_checkpoint("not_a_model", io.BytesIO())  # type: ignore[arg-type]
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(Path("nonexistent_saturn_checkpoint_file.pt"))
