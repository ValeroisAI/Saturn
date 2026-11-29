import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

import torch

from saturn import eval_recall
from saturn.checkpoint import load_checkpoint, save_checkpoint
from saturn.model import CausalLM, ModelConfig
from saturn.token_episode import token_vocab_size


def _blob(architecture: str, vocab: int | None = None, max_context: int = 1_000_000) -> io.BytesIO:
    torch.manual_seed(3)
    config = ModelConfig(vocab or token_vocab_size(), width=16, layers=1, heads=2,
                         max_context=max_context)
    data = io.BytesIO()
    save_checkpoint(CausalLM(config, architecture), data)
    return data


def _cli(blobs: dict, *extra: str) -> dict:
    out = io.StringIO()
    argv = ["--checkpoints", *blobs, "--bindings", "4", "6", "--lengths", "64",
            "--queries", "3", "--rewrites-per-key", "0.5", "--eval-batch-size", "2",
            "--eval-batches", "1", *extra]
    with mock.patch.object(eval_recall, "load_checkpoint",
                           lambda path, device: load_checkpoint(blobs[str(path)], device)):
        with contextlib.redirect_stdout(out):
            eval_recall.main(argv)
    return json.loads(out.getvalue())


class EvalRecallTests(unittest.TestCase):
    def test_sweep_json_mixed_checkpoints_and_stream_only_recurrent(self):
        blobs = {"d.pt": _blob("delta"), "a.pt": _blob("attention")}
        report = _cli(blobs, "--stream-lengths", "100", "--stream-key-noise", "0.25",
                      "--stream-eval-repeats", "2")
        delta, attention = report["checkpoints"]
        self.assertEqual((delta["architecture"], attention["architecture"]), ("delta", "attention"))
        self.assertTrue(delta["parameters"] > 0 and delta["config"]["vocab_size"] == 86)
        self.assertEqual([r["mode"] for r in delta["results"]],
                         ["context", "stream", "stream", "context", "stream", "stream"])
        self.assertEqual([r["mode"] for r in attention["results"]], ["context", "context"])
        self.assertTrue(attention["stream_skipped"] and not delta["stream_skipped"])
        first = delta["results"][0]
        self.assertEqual((first["bindings"], first["rewrites"], first["queries"], first["length"]),
                         (4, 2, 3, 64))
        self.assertEqual(first["recall"]["earlier"]["queries"] + first["recall"]["later"]["queries"], 6)
        self.assertIn("rewritten", delta["results"][1]["recall"])

    def test_same_samples_across_checkpoints(self):
        blobs = {"one.pt": _blob("delta"), "two.pt": _blob("delta")}
        one, two = _cli(blobs)["checkpoints"]
        self.assertEqual(one["results"], two["results"])

    def test_stream_pair_cycle_keeps_phase_across_chunks(self):
        with mock.patch.object(CausalLM, "stream", autospec=True, side_effect=CausalLM.stream) as stream:
            result = _cli({"d.pt": _blob("delta")}, "--stream-lengths", "547",
                          "--stream-pair-cycle", "1:2", "3:4", "5:6", "--stream-measure-drift")
        first_stream = result["checkpoints"][0]["results"][1]
        self.assertEqual(first_stream["pair_distractors"], 260)
        self.assertGreaterEqual(first_stream["relative_memory_drift"], 0)
        first_chunk, second_chunk = (call.args[1][0] for call in stream.call_args_list[1:3])
        cycle = torch.tensor([1, 66, 3, 68, 5, 70])
        expected = cycle[torch.arange(520) % cycle.numel()]
        torch.testing.assert_close(torch.cat((first_chunk, second_chunk[:-1])), expected)
        self.assertIn(second_chunk[-1].item(), range(82, 86))

    def test_stream_pair_cycle_rejects_invalid_and_conflicting_setup(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in (("1:16",), ("1",), ("1:2", "--stream-pair-noise", "1")):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    _cli({"d.pt": _blob("delta")}, "--stream-lengths", "80",
                         "--stream-pair-cycle", *extra)

    def test_rejects_wrong_vocab_context_and_bad_fit(self):
        with self.assertRaises(SystemExit):
            _cli({"v.pt": _blob("delta", vocab=40)})
        with self.assertRaises(SystemExit):
            _cli({"c.pt": _blob("delta", max_context=32)})
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                _cli({"d.pt": _blob("delta")}, "--stream-lengths", "10")
            with self.assertRaises(SystemExit):
                _cli({"d.pt": _blob("delta")}, "--stream-key-noise", "0.1")

    def test_checkpoint_paths_must_be_distinct(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            eval_recall.main(["--checkpoints", "x.pt", "x.pt", "--bindings", "4", "--lengths", "64"])
        self.assertFalse(Path("x.pt").exists())

    def test_overlarge_rewrite_counts_fail_before_checkpoint_loading(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            eval_recall.main(["--checkpoints", "x.pt", "--bindings", "64", "--lengths", "2048",
                              "--rewrites-per-key", "1e308"])
        self.assertIn("rewrite count exceeds", err.getvalue())


if __name__ == "__main__":
    unittest.main()
