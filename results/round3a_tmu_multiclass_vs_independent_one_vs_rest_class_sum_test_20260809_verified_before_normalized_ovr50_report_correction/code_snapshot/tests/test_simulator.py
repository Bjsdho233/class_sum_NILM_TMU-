"""
Simulator MVP 的基础验收测试。

测试覆盖 trace 契约、功率恒等式、基本状态转移、双 mask、anchor 并发集合、
counterfactual 共享、split 隔离和可复现性。测试只检查 Phase 1 数据层，
不涉及窗口、Booleanization 或 TM。

运行：python -B -m unittest discover -s tests -p "test_simulator.py" -v
"""

import math
import unittest
from collections import Counter, defaultdict

import numpy as np

from simulator import APPLIANCES, generate_eval_traces, generate_train_traces


TRACE_FIELDS = {
    "time_s",
    "device_power_w",
    "device_stage",
    "session_active_mask",
    "electrical_active_mask",
    "background_power_w",
    "aggregate_power_w",
    "metadata",
}


def active_set(trace, index=None):
    if index is None:
        index = trace["metadata"]["anchor_index"]
    mask = trace["electrical_active_mask"][index]
    return tuple(appliance for i, appliance in enumerate(APPLIANCES) if mask[i])


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = generate_train_traces(2, seed=17)
        cls.validation = generate_eval_traces("validation", seed=17)
        cls.test = generate_eval_traces("test", seed=17)

    def test_trace_contract(self):
        for trace in self.train + self.validation + self.test:
            self.assertEqual(set(trace), TRACE_FIELDS)
            n_samples = len(trace["time_s"])
            self.assertEqual(trace["device_power_w"].shape, (n_samples, 3))
            self.assertEqual(trace["device_stage"].shape, (n_samples, 3))
            self.assertEqual(trace["session_active_mask"].shape, (n_samples, 3))
            self.assertEqual(trace["electrical_active_mask"].shape, (n_samples, 3))
            self.assertEqual(trace["background_power_w"].shape, (n_samples,))
            self.assertEqual(trace["aggregate_power_w"].shape, (n_samples,))

            self.assertTrue(np.issubdtype(trace["time_s"].dtype, np.floating))
            self.assertTrue(np.issubdtype(trace["device_power_w"].dtype, np.floating))
            self.assertEqual(trace["session_active_mask"].dtype, np.bool_)
            self.assertEqual(trace["electrical_active_mask"].dtype, np.bool_)
            self.assertTrue(np.all(np.isfinite(trace["aggregate_power_w"])))
            self.assertTrue(np.all(trace["aggregate_power_w"] >= 0.0))
            self.assertGreater(np.unique(trace["aggregate_power_w"]).size, 2)

            metadata = trace["metadata"]
            np.testing.assert_array_equal(
                trace["time_s"],
                np.arange(n_samples, dtype=np.float64) * metadata["sample_period_seconds"],
            )
            self.assertEqual(metadata["device_names"], APPLIANCES)
            self.assertEqual(metadata["sample_period_seconds"], 3.0)
            self.assertFalse(metadata["sample_period_confirmed"])
            self.assertIn("pending", metadata["sample_period_source"])

    def test_power_identity_and_standby(self):
        for trace in self.train + self.validation + self.test:
            expected = trace["background_power_w"] + trace["device_power_w"].sum(axis=1)
            np.testing.assert_allclose(trace["aggregate_power_w"], expected)

        background_only = [t for t in self.validation if t["metadata"]["k"] == 0]
        self.assertTrue(background_only)
        for trace in background_only:
            self.assertTrue(np.all(trace["device_stage"] == "standby"))
            self.assertFalse(np.any(trace["session_active_mask"]))
            self.assertFalse(np.any(trace["electrical_active_mask"]))
            self.assertTrue(np.all(trace["device_power_w"] > 0.0))

    def test_basic_transitions_and_two_masks(self):
        trace = next(t for t in self.validation if t["metadata"]["variant"] == "triple")
        allowed = {
            "fridge": {
                ("standby", "startup"),
                ("startup", "run"),
                ("run", "standby"),
            },
            "microwave": {
                ("standby", "startup"),
                ("startup", "heating"),
                ("heating", "duty_off"),
                ("duty_off", "heating"),
                ("heating", "cooldown"),
                ("cooldown", "standby"),
            },
            "dishwasher": {
                ("standby", "fill"),
                ("fill", "wash"),
                ("wash", "heat"),
                ("heat", "pause"),
                ("pause", "rinse"),
                ("rinse", "dry"),
                ("dry", "standby"),
            },
        }
        session_stages = {
            "fridge": {"startup", "run"},
            "microwave": {"startup", "heating", "duty_off", "cooldown"},
            "dishwasher": {"fill", "wash", "heat", "pause", "rinse", "dry"},
        }
        electrical_stages = {
            "fridge": {"startup", "run"},
            "microwave": {"heating"},
            "dishwasher": {"wash", "heat", "rinse", "dry"},
        }

        for i, appliance in enumerate(APPLIANCES):
            stages = trace["device_stage"][:, i]
            transitions = {
                (left, right)
                for left, right in zip(stages[:-1], stages[1:])
                if left != right
            }
            self.assertEqual(transitions, allowed[appliance])
            np.testing.assert_array_equal(
                trace["session_active_mask"][:, i],
                np.isin(stages, tuple(session_stages[appliance])),
            )
            np.testing.assert_array_equal(
                trace["electrical_active_mask"][:, i],
                np.isin(stages, tuple(electrical_stages[appliance])),
            )

        self.assertTrue(
            np.all(trace["electrical_active_mask"] <= trace["session_active_mask"])
        )
        microwave = APPLIANCES.index("microwave")
        dishwasher = APPLIANCES.index("dishwasher")
        for column, stage in ((microwave, "duty_off"), (dishwasher, "pause")):
            rows = trace["device_stage"][:, column] == stage
            self.assertTrue(np.any(rows))
            self.assertTrue(np.all(trace["session_active_mask"][rows, column]))
            self.assertFalse(np.any(trace["electrical_active_mask"][rows, column]))
            self.assertTrue(np.all(trace["device_power_w"][rows, column] > 0.0))

    def test_anchor_guard_and_balanced_active_sets(self):
        expected_sets = {
            (),
            ("fridge",),
            ("microwave",),
            ("dishwasher",),
            ("fridge", "microwave"),
            ("fridge", "dishwasher"),
            ("microwave", "dishwasher"),
            APPLIANCES,
        }
        for traces in (self.validation, self.test):
            counts = Counter()
            set_counts = Counter()
            for trace in traces:
                metadata = trace["metadata"]
                actual = active_set(trace)
                self.assertEqual(actual, metadata["active_set"])
                self.assertEqual(actual, metadata["scheduled_active_set"])
                counts[len(actual)] += 1
                set_counts[actual] += 1

                anchor = metadata["anchor_index"]
                guard = metadata["guard_samples"]
                for i in range(anchor - guard, anchor + guard + 1):
                    self.assertEqual(active_set(trace, i), actual)
                for column, appliance in enumerate(APPLIANCES):
                    guard_stage = trace["device_stage"][anchor - guard:anchor + guard + 1, column]
                    if appliance in actual:
                        self.assertEqual(np.unique(guard_stage).size, 1)
                    else:
                        self.assertTrue(np.all(guard_stage == "standby"))

            self.assertEqual(counts, Counter({0: 6, 1: 6, 2: 6, 3: 6}))
            self.assertEqual(set(set_counts), expected_sets)
            for active in expected_sets:
                expected_count = 6 if len(active) in {0, 3} else 2
                self.assertEqual(set_counts[active], expected_count)

        guard_trace = generate_eval_traces(
            "validation", seed=9, anchor_guard_seconds=10.0
        )[1]
        self.assertEqual(guard_trace["metadata"]["guard_samples"], math.ceil(10.0 / 3.0))

    def test_train_is_stable_and_isolated(self):
        class_counts = Counter()
        for trace in self.train:
            metadata = trace["metadata"]
            actual = active_set(trace)
            self.assertEqual(len(actual), 1)
            self.assertEqual(metadata["variant"], "isolated")
            self.assertTrue(np.all(trace["electrical_active_mask"].sum(axis=1) <= 1))

            active_columns = np.any(trace["electrical_active_mask"], axis=0)
            self.assertEqual(int(active_columns.sum()), 1)
            class_counts[actual[0]] += 1
            for i, appliance in enumerate(APPLIANCES):
                if appliance != actual[0]:
                    self.assertTrue(np.all(trace["device_stage"][:, i] == "standby"))

        self.assertEqual(class_counts, Counter({appliance: 2 for appliance in APPLIANCES}))

    def test_counterfactual_groups_share_components(self):
        groups = defaultdict(list)
        for trace in self.validation:
            groups[trace["metadata"]["counterfactual_group_id"]].append(trace)

        self.assertEqual(len(groups), 6)
        for traces in groups.values():
            self.assertEqual(len(traces), 4)
            by_k = {trace["metadata"]["k"]: trace for trace in traces}
            background, isolated, pair, triple = (by_k[k] for k in range(4))

            self.assertTrue(set(active_set(isolated)) < set(active_set(pair)))
            self.assertTrue(set(active_set(pair)) < set(active_set(triple)))
            for trace in traces[1:]:
                np.testing.assert_array_equal(
                    trace["background_power_w"], background["background_power_w"]
                )
                np.testing.assert_array_equal(trace["time_s"], background["time_s"])

            focus = isolated["metadata"]["focus_appliance"]
            partner = pair["metadata"]["overlap_appliance"]
            focus_column = APPLIANCES.index(focus)
            partner_column = APPLIANCES.index(partner)
            for field in (
                "device_power_w",
                "device_stage",
                "session_active_mask",
                "electrical_active_mask",
            ):
                np.testing.assert_array_equal(
                    isolated[field][:, focus_column], pair[field][:, focus_column]
                )
                np.testing.assert_array_equal(
                    pair[field][:, focus_column], triple[field][:, focus_column]
                )
                np.testing.assert_array_equal(
                    pair[field][:, partner_column], triple[field][:, partner_column]
                )

            np.testing.assert_allclose(
                pair["aggregate_power_w"] - isolated["aggregate_power_w"],
                pair["device_power_w"][:, partner_column]
                - isolated["device_power_w"][:, partner_column],
            )

    def test_split_isolation(self):
        split_traces = {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }
        profiles = {}
        groups = {}
        episodes = {}
        for split, traces in split_traces.items():
            self.assertTrue(all(t["metadata"]["split"] == split for t in traces))
            profiles[split] = {t["metadata"]["profile_id"] for t in traces}
            groups[split] = {t["metadata"]["counterfactual_group_id"] for t in traces}
            episodes[split] = {
                episode
                for trace in traces
                for episode in trace["metadata"]["episode_ids"].values()
            }

        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertTrue(profiles[left].isdisjoint(profiles[right]))
            self.assertTrue(groups[left].isdisjoint(groups[right]))
            self.assertTrue(episodes[left].isdisjoint(episodes[right]))

    def test_reproducibility_and_generic_pulse(self):
        first = generate_eval_traces("validation", seed=31)
        second = generate_eval_traces("validation", seed=31)
        for left, right in zip(first, second):
            for field in TRACE_FIELDS - {"metadata"}:
                np.testing.assert_array_equal(left[field], right[field])
            self.assertEqual(left["metadata"], right["metadata"])

        sample = first[9]
        metadata = sample["metadata"]
        replayed = generate_eval_traces(metadata["split"], seed=metadata["seed"])
        replay = next(
            trace
            for trace in replayed
            if trace["metadata"]["group_index"] == metadata["group_index"]
            and trace["metadata"]["variant"] == metadata["variant"]
        )
        for field in TRACE_FIELDS - {"metadata"}:
            np.testing.assert_array_equal(sample[field], replay[field])

        changed = generate_eval_traces("validation", seed=32)
        self.assertFalse(
            np.array_equal(first[0]["background_power_w"], changed[0]["background_power_w"])
        )

        plain = generate_eval_traces("validation", seed=41)[0]
        pulsed = generate_eval_traces(
            "validation", seed=41, high_power_pulse=(60.0, 30.0, 1500.0)
        )[0]
        difference = pulsed["background_power_w"] - plain["background_power_w"]
        expected = np.zeros_like(difference)
        expected[20:30] = 1500.0
        np.testing.assert_allclose(difference, expected)
        self.assertEqual(active_set(pulsed), ())

    def test_sample_period_is_configurable(self):
        traces = generate_train_traces(
            1,
            seed=51,
            duration_seconds=900.0,
            sample_period_seconds=2.0,
            anchor_guard_seconds=10.0,
        )
        for trace in traces:
            self.assertEqual(trace["metadata"]["sample_period_seconds"], 2.0)
            self.assertEqual(trace["metadata"]["guard_samples"], 5)
            np.testing.assert_allclose(np.diff(trace["time_s"]), 2.0)

        with self.assertRaises(ValueError):
            generate_train_traces(1, duration_seconds=120.0)


if __name__ == "__main__":
    unittest.main()
