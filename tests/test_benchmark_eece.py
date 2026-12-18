import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class EECEBenchmarkTests(unittest.TestCase):
    def test_fallback_is_idempotent_and_preserves_raw_result(self):
        sys.path.insert(0, str(ROOT / "experiments"))
        from experiments.Benchmarks import (
            apply_eece_lire_fallback,
            update_eece_fallback_build_time,
        )

        for lire_valid in (True, False):
            row = {
                "eece_valid": False,
                "eece_explain_time": 0.3,
                "eece_error": "invalid one-hot",
                "eece_cf": [0, 0],
                "eece_rf_valid": True,
                "eece_feasible": False,
                "lire_valid": lire_valid,
                "lire_explain_time": 0.7,
                "lire_cf": [0, 1] if lire_valid else None,
                "lire_cost": 1.0,
            }
            self.assertTrue(apply_eece_lire_fallback(row))
            self.assertEqual(row["eece_explain_time"], 1.0)
            self.assertEqual(row["eece_valid"], lire_valid)
            self.assertEqual(row["eece_cf"], row["lire_cf"])
            self.assertEqual(row["eece_raw_result"]["eece_error"], "invalid one-hot")
            self.assertNotIn("eece_feasible", row)
            self.assertFalse(apply_eece_lire_fallback(row))
            self.assertEqual(row["eece_explain_time"], 1.0)
        valid = {"eece_valid": True, "eece_explain_time": 0.3}
        self.assertFalse(apply_eece_lire_fallback(valid))
        self.assertEqual(valid, {"eece_valid": True, "eece_explain_time": 0.3})
        header = {"eece_build_time": 2.0, "lire_build_time": 3.0}
        update_eece_fallback_build_time(header)
        update_eece_fallback_build_time(header)
        self.assertEqual(header["eece_build_time"], 5.0)

    def test_pipeline_fallback_reuses_or_lazily_computes_lire(self):
        sys.path.insert(0, str(ROOT / "experiments"))
        import numpy as np

        from experiments.Benchmarks import BenchmarkConfig, resume_saved_run

        config = BenchmarkConfig(learner="kdtree", methods=("eece",))
        context = Mock(
            X_train=np.array([[0.0], [1.0]]),
            y_train=np.array([0, 1]),
            X_test=np.array([[0.0]]),
            y_test=np.array([0]),
            feature_names=["x"],
            feature_types=["F"],
            train_feature_possible_values=[[]],
            onehot_groups=[],
        )
        forest = Mock(
            predict=lambda x: np.zeros(len(x)),
            score=lambda x, y: 1.0,
            classes_=np.array([0, 1]),
        )
        lire_result = {
            "lire_valid": True,
            "lire_cf": [1.0],
            "lire_cost": 1.0,
            "lire_explain_time": 0.7,
            "lire_error": None,
        }
        for cached in (True, False):
            with self.subTest(cached=cached), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "performances_Seeds_estimators100_depth5_seed1.json"
                header = {"eece_build_time": 2.0, "eece_build_error": None}
                row = {
                    "query": [0.0],
                    "query_label": 0,
                    "target_label": 1,
                    "eece_valid": False,
                    "eece_explain_time": 0.3,
                }
                if cached:
                    row.update(lire_result)
                    header["lire_build_time"] = 3.0
                path.write_text(json.dumps([header, row]))
                with (
                    patch(
                        "experiments.Benchmarks.build_dataset_context",
                        return_value=context,
                    ),
                    patch("experiments.Benchmarks.train_rf", return_value=forest),
                    patch("experiments.Benchmarks.check_rf"),
                    patch(
                        "experiments.Benchmarks.build_eece",
                        side_effect=AssertionError("Must reuse EECE attempt"),
                    ),
                    patch(
                        "experiments.Benchmarks.build_lire_explainer",
                        return_value=(
                            object(),
                            {"lire_build_time": 3.0, "lire_build_error": None},
                        ),
                    ) as build,
                    patch(
                        "experiments.Benchmarks.explain_with_lire",
                        return_value=lire_result,
                    ) as query,
                ):
                    resume_saved_run(path, config)
                    result = json.loads(path.read_text())
                    self.assertEqual(result[1]["eece_explain_time"], 1.0)
                    self.assertTrue(result[1]["eece_valid"])
                    self.assertEqual(result[0]["eece_build_time"], 5.0)
                    self.assertEqual(query.call_count, 0 if cached else 1)
                    self.assertEqual(build.call_count, 0 if cached else 1)
                    resume_saved_run(path, config)
                    self.assertEqual(json.loads(path.read_text()), result)

    def test_retrain_uses_original_recipe_without_loading_or_overwriting_pickle(self):
        sys.path.insert(0, str(ROOT / "experiments"))
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier

        from experiments.Benchmarks import build_config, build_parser, train_rf

        X = np.array([[0, 1], [1, 0], [2, 1], [3, 0], [4, 1], [5, 0]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])
        expected = RandomForestClassifier(
            n_estimators=3, max_depth=2, random_state=5
        ).fit(X, y)
        for tree in expected.estimators_:
            tree.tree_.threshold[:] = [
                np.float32(round(t)) for t in tree.tree_.threshold
            ]
        with (
            patch(
                "experiments.Benchmarks.joblib.load",
                side_effect=AssertionError("Must not load old pickle"),
            ),
            patch(
                "experiments.Benchmarks.joblib.dump",
                side_effect=AssertionError("Must not overwrite forest"),
            ),
            patch(
                "experiments.Benchmarks.get_feature_data",
                return_value=(["D", "B"], [[], []]),
            ),
        ):
            actual = train_rf(
                "Seeds", X, y, seed=5, n_estimators=3, max_depth=2, retrain=True
            )
        for actual_tree, expected_tree in zip(actual.estimators_, expected.estimators_):
            np.testing.assert_array_equal(
                actual_tree.tree_.threshold, expected_tree.tree_.threshold
            )
            np.testing.assert_array_equal(
                actual_tree.tree_.feature, expected_tree.tree_.feature
            )
            np.testing.assert_array_equal(
                actual_tree.tree_.value, expected_tree.tree_.value
            )
        config = build_config(
            build_parser().parse_args(["--methods", "eece", "--retrain-rf"])
        )
        self.assertTrue(config.retrain_rf)
        self.assertEqual(config.methods, ("eece",))

    def test_worker_preserves_results_and_resumes_after_interruption(self):
        sys.path.insert(0, str(ROOT / "experiments"))
        import numpy as np

        from experiments.Benchmarks import BenchmarkConfig, resume_saved_run

        config = BenchmarkConfig(learner="kdtree", methods=("eece",))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "performances_Seeds_estimators100_depth5_seed1.json"
            original = [
                {"mip_build_time": 3, "method_timeout_seconds": 17},
                {"query": [0.0], "query_label": 0, "target_label": 1, "mip_cost": 1},
                {"query": [0.0], "query_label": 0, "target_label": 1, "mip_cost": 2},
            ]
            path.write_text(json.dumps(original))
            answer = dict(
                eece_time_seconds=0.1,
                eece_distance=1,
                eece_counterfactual=[1],
                eece_valid=True,
                eece_rf_valid=True,
                eece_feasible=True,
                eece_error="",
            )
            context = Mock(
                X_train=np.array([[0.0], [1.0]]),
                y_train=np.array([0, 1]),
                X_test=np.array([[0.0]]),
                y_test=np.array([0]),
                feature_names=["x"],
                feature_types=["F"],
                train_feature_possible_values=[[]],
                onehot_groups=[],
            )
            forest = Mock(
                predict=lambda x: np.zeros(len(x)),
                score=lambda x, y: 1.0,
                classes_=np.array([0, 1]),
            )
            with (
                patch(
                    "experiments.Benchmarks.build_dataset_context", return_value=context
                ),
                patch("experiments.Benchmarks.train_rf", return_value=forest),
                patch("experiments.Benchmarks.check_rf"),
                patch(
                    "experiments.Benchmarks.get_samples",
                    side_effect=AssertionError("Must use saved queries"),
                ),
                patch(
                    "experiments.Benchmarks.build_mip_explainer",
                    side_effect=AssertionError("Other baseline ran"),
                ),
                patch(
                    "experiments.Benchmarks.build_cfmaps",
                    side_effect=AssertionError("Other baseline ran"),
                ),
                patch(
                    "experiments.Benchmarks.build_lire_explainer",
                    side_effect=AssertionError("Other baseline ran"),
                ),
                patch(
                    "experiments.Benchmarks.build_dice_explainer",
                    side_effect=AssertionError("Other baseline ran"),
                ),
                patch(
                    "experiments.Benchmarks.explain_with_ftweak",
                    side_effect=AssertionError("Other baseline ran"),
                ),
                patch(
                    "experiments.Benchmarks.build_eece",
                    return_value=(
                        object(),
                        {"eece_build_seconds": 0.2, "eece_build_error": None},
                    ),
                ),
                patch(
                    "experiments.Benchmarks.query_eece",
                    side_effect=[answer, SystemExit(143)],
                ) as query,
            ):
                with self.assertRaises(SystemExit):
                    resume_saved_run(path, config)
                partial = json.loads(path.read_text())
                self.assertEqual(partial[1]["eece_explain_time"], 0.1)
                self.assertNotIn("eece_explain_time", partial[2])
                query.side_effect = None
                query.return_value = answer
                query.reset_mock()
                resume_saved_run(path, config)
                self.assertEqual(query.call_count, 1)
                completed = path.read_text()
                resume_saved_run(path, config)
                self.assertEqual(query.call_count, 1)
                self.assertEqual(path.read_text(), completed)
                for old, new in zip(original, json.loads(completed)):
                    self.assertTrue(all(new[k] == v for k, v in old.items()))
                cached = json.loads(completed)
                cached[0].update(
                    eece_raw_build_time=9.0,
                    eece_build_time=12.0,
                    eece_lire_build_time=3.0,
                    lire_build_time=3.0,
                )
                cached[1].update(
                    eece_fallback_applied=True,
                    eece_raw_result={},
                    lire_explain_time=0.7,
                    lire_cf=[1.0],
                    lire_valid=True,
                )
                path.write_text(json.dumps(cached))
                before_force = path.read_bytes()
                query.reset_mock()
                resume_saved_run(path, config, force_eece=True)
                self.assertEqual(query.call_count, 2)
                backups = list(root.glob("*.bak"))
                self.assertEqual(len(backups), 1)
                self.assertEqual(backups[0].read_bytes(), before_force)
                forced = json.loads(path.read_text())
                self.assertEqual(forced[0]["eece_build_time"], 0.2)
                self.assertNotIn("eece_raw_build_time", forced[0])
                self.assertNotIn("eece_fallback_applied", forced[1])
                for old, new in zip(cached, forced):
                    self.assertEqual(
                        {k: v for k, v in old.items() if not k.startswith("eece_")},
                        {k: v for k, v in new.items() if not k.startswith("eece_")},
                    )
                mismatched = json.loads(completed)
                mismatched[1]["query_label"] = 1
                path.write_text(json.dumps(mismatched))
                with self.assertRaisesRegex(
                    ValueError, "query 1 has saved label 1.*predicts 0"
                ):
                    resume_saved_run(path, config, force_eece=True)
                self.assertEqual(json.loads(path.read_text()), mismatched)
                self.assertEqual(len(list(root.glob("*.bak"))), 1)


if __name__ == "__main__":
    unittest.main()
