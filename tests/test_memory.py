import random
import unittest

from saturn import ReflexMemory
from saturn.benchmark import AttentionMemory, make_workload, run_case


class ReflexMemoryTests(unittest.TestCase):
    def test_reads_only_observe_previous_writes(self):
        memory = ReflexMemory(banks=4, slots_per_bank=4)
        self.assertIsNone(memory.read(5))
        memory.write(5, 0)
        memory.write(17, 9)
        self.assertEqual(memory.read(5), 0)
        self.assertEqual(memory.read(17), 9)
        memory.write(5, 10)
        self.assertEqual(memory.read(5), 10)
        self.assertEqual(memory.read(17), 9)
        self.assertEqual(memory.evictions, 0)

    def test_collisions_evict_oldest_candidate_and_never_return_wrong_tag(self):
        memory = ReflexMemory(banks=2, slots_per_bank=1)
        memory.write(1, 10)
        memory.write(2, 20)
        self.assertEqual(memory.read(1), 10)
        memory.write(3, 30)
        self.assertIsNone(memory.read(1))
        self.assertEqual(memory.read(2), 20)
        self.assertEqual(memory.read(3), 30)
        self.assertEqual(memory.evictions, 1)

    def test_rewrite_refreshes_eviction_order_without_using_an_extra_slot(self):
        memory = ReflexMemory(banks=2, slots_per_bank=1)
        memory.write(1, 10)
        memory.write(2, 20)
        memory.write(2, 21)
        memory.write(1, 11)
        memory.write(3, 30)
        self.assertEqual(memory.read(1), 11)
        self.assertIsNone(memory.read(2))
        self.assertEqual(memory.read(3), 30)
        self.assertEqual(memory.evictions, 1)

    def test_storage_is_fixed_and_only_evicted_keys_can_miss(self):
        memory = ReflexMemory(banks=4, slots_per_bank=8)
        rng = random.Random(2026)
        oracle = {}
        for _ in range(500):
            key, value = rng.randrange(64), rng.randrange(1000)
            memory.write(key, value)
            oracle[key] = value
            self.assertEqual(memory.read(key), value)
            residents = {key: result for key in range(64) if (result := memory.read(key)) is not None}
            self.assertLessEqual(len(residents), 32)
            self.assertTrue(all(oracle[key] == value for key, value in residents.items()))
        self.assertEqual(memory.state_bytes, 32 * 24)
        self.assertGreater(memory.evictions, 0)

    def test_invalid_write_cannot_damage_resident_value(self):
        memory = ReflexMemory(banks=1, slots_per_bank=1)
        largest = (1 << 63) - 1
        memory.write(largest, largest)
        with self.assertRaises(TypeError):
            memory.write(1, 0.5)
        with self.assertRaises(ValueError):
            memory.write(1, largest + 1)
        self.assertEqual(memory.read(largest), largest)
        self.assertEqual(memory.evictions, 0)


class BenchmarkTests(unittest.TestCase):
    def test_sdpa_selects_the_latest_exact_key_with_a_miss_sentinel(self):
        for writes, expected in [
            ([], {0: None}),
            ([(0, 7), (1, 9), (0, 0), (3, 255)], {0: 0, 1: 9, 2: None, 3: 255}),
        ]:
            attention = AttentionMemory(writes)
            for key, value in expected.items():
                self.assertEqual(attention.read(attention.prepare(key)), value)

    def test_workload_has_disjoint_age_groups_and_unseen_keys(self):
        writes, queries = make_workload(512, "expanding", 42, 48)
        queried = [key for group in queries.values() for key in group]
        self.assertEqual(len(queried), len(set(queried)))
        self.assertTrue(set(queries["unseen"]).isdisjoint(dict(writes)))
        self.assertLess(len(dict(writes)), len(writes))
        self.assertTrue(all(queries.values()))

    def test_benchmark_detects_capacity_failures_without_false_hits(self):
        row = run_case(256, "expanding", 42, banks=2, slots=4, queries_per_group=16, repeats=2)
        old = row["quality"]["old"]
        unseen = row["quality"]["unseen"]
        self.assertLess(old["reflex_correct"], old["attention_correct"])
        self.assertEqual(unseen["reflex_correct"], unseen["queries"])
        self.assertEqual(sum(group["reflex_false_hits"] for group in row["quality"].values()), 0)
