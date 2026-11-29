import contextlib
import io
import json
import tracemalloc
import unittest

from saturn.stream_benchmark import (
    _MAX_STREAM_LENGTH,
    _TAG_DISTINCT,
    _TAG_HOT,
    _TAG_UNSEEN,
    _WORKLOADS,
    _stream_key,
    main,
    run_stream_case,
)


class StreamBenchmarkTests(unittest.TestCase):
    def test_valid_workloads_verify_hot_pressure_old_and_unseen_probes(self):
        reuse = run_stream_case(
            length=256,
            workload="reuse",
            seed=7,
            banks=4,
            slots_per_bank=16,
            hot_keys=16,
            queries_per_group=16,
            inline_probes=16,
            repeats=2,
        )
        self.assertEqual(reuse["events"]["stream_length"], 256)
        self.assertEqual(reuse["events"]["hot_writes"], 256)
        self.assertEqual(reuse["events"]["distinct_writes"], 0)
        self.assertEqual(reuse["events"]["evictions"], 0)
        self.assertEqual(reuse["events"]["inline_hot_hits"], reuse["events"]["inline_hot_probes"])
        self.assertEqual(reuse["events"]["inline_hot_false_hits"], 0)
        self.assertEqual(reuse["probes"]["hot"]["correct"], reuse["probes"]["hot"]["probes"])
        self.assertEqual(reuse["probes"]["unseen"]["correct"], reuse["probes"]["unseen"]["probes"])
        self.assertEqual(reuse["state_bytes"], 24 * 4 * 16)

        pressure = run_stream_case(
            length=512,
            workload="pressure",
            seed=19,
            banks=2,
            slots_per_bank=8,
            hot_keys=8,
            hot_stride=8,
            queries_per_group=16,
            inline_probes=16,
            repeats=2,
        )
        events = pressure["events"]
        self.assertEqual(events["stream_length"], 512)
        self.assertEqual(events["hot_writes"] + events["distinct_writes"], 512)
        self.assertGreater(events["distinct_writes"], 0)
        self.assertGreater(events["evictions"], 0)
        self.assertEqual(events["inline_hot_false_hits"], 0)
        self.assertGreater(pressure["probes"]["old"]["probes"], 0)
        self.assertGreater(pressure["probes"]["recent_distinct"]["probes"], 0)
        self.assertEqual(
            pressure["probes"]["unseen"]["correct"],
            pressure["probes"]["unseen"]["probes"],
        )
        self.assertEqual(
            sum(group["false_hits"] for group in pressure["probes"].values()),
            0,
        )
        self.assertGreater(pressure["write_elapsed_s"], 0.0)
        self.assertGreater(pressure["write_throughput_ops_per_s"], 0.0)
        self.assertGreater(pressure["decode_us_per_query"], 0.0)
        self.assertEqual(pressure["state_bytes"], 24 * 2 * 8)

    def test_stream_length_limit_and_cli_validation(self):
        self.assertEqual(_MAX_STREAM_LENGTH, 1_000_000)
        self.assertEqual(_WORKLOADS, ("reuse", "pressure"))

        for bad_length in (0, -5, _MAX_STREAM_LENGTH + 1):
            with self.assertRaises(ValueError):
                run_stream_case(length=bad_length, workload="reuse", seed=7)

        with self.assertRaises(ValueError):
            run_stream_case(length=16, workload="unknown", seed=7)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main(["--lengths", str(_MAX_STREAM_LENGTH + 1)])
            self.assertNotEqual(ctx.exception.code, 0)

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main([
                "--lengths", "64",
                "--workloads", "reuse", "pressure",
                "--seeds", "7",
                "--banks", "2",
                "--slots-per-bank", "8",
                "--hot-keys", "8",
                "--queries-per-group", "8",
                "--inline-probes", "4",
                "--repeats", "1",
            ])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["max_stream_length"], 1_000_000)
        self.assertEqual(len(payload["results"]), 2)

    def test_key_mapping_is_disjoint_and_incremental_memory_stays_bounded(self):
        seen = set()
        for tag in (_TAG_HOT, _TAG_DISTINCT, _TAG_UNSEEN):
            for idx in range(500):
                key = _stream_key(123456, tag, idx)
                self.assertGreaterEqual(key, 0)
                self.assertLessEqual(key, (1 << 63) - 1)
                self.assertNotIn(key, seen)
                seen.add(key)

        tracemalloc.start()
        try:
            run_stream_case(
                length=20_000,
                workload="pressure",
                seed=42,
                banks=4,
                slots_per_bank=64,
                hot_keys=32,
                queries_per_group=32,
                inline_probes=16,
                repeats=1,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak_bytes, 512 * 1024)
