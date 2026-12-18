"""Run with python -m unittest tests.test_obj7_binary_grid."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class Obj7BinaryGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if compiler is None:
            raise unittest.SkipTest("C++ compiler required")
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        cls.binary = cls.root / "bornAgain"
        source = (
            Path(__file__).resolve().parents[1]
            / "cfmaps/utils/src/born_again_dp"
        )
        sources = (
            "main",
            "BornAgainDecisionTree",
            "InnerApproximation",
            "FSpace",
            "RandomForest",
        )
        subprocess.run(
            [compiler, "-std=c++17", "-O2", "-pthread", "-o", str(cls.binary)]
            + [str(source / f"{name}.cpp") for name in sources],
            check=True,
            capture_output=True,
            text=True,
        )

    def run_forest(
        self,
        *,
        binary_type=False,
        onehot=False,
        objective=7,
        training=None,
        live_first=False,
        limit=100,
    ):
        forest = self.root / "forest.txt"
        forest.write_text(
            "DATASET_NAME: synthetic\nENSEMBLE: RF\nNB_TREES: 4\n"
            "NB_FEATURES: 2\nNB_CLASSES: 2\nMAX_TREE_DEPTH: 1\nFormat: nodes\n\n"
            + "".join(
                f"[TREE {i}]\nNB_NODES: 3\n0 IN 1 2 0 {threshold} 0 -1 -1 -1\n"
                "1 LN -1 -1 -1 -1 1 0 1 0\n2 LN -1 -1 -1 -1 1 1 0 1\n\n"
                for i, threshold in enumerate((0, 0.25, 0.5, 0.75))
            )
        )
        prefix = self.root / self._testMethodName
        command = [
            str(self.binary),
            str(forest),
            str(prefix),
        ]
        if objective is not None:
            command += ["-obj", str(objective), "-trees", "4"]
        if binary_type:
            types = self.root / "types.csv"
            types.write_text("B,F\n")
            command += ["-featurelist", str(types)]
        if onehot:
            command += ["-onehot", "0,1"]
        environment = {k: v for k, v in os.environ.items() if not k.startswith("BA_")}
        if limit is not None:
            environment["BA_INNER_MIN_RECTANGLES"] = str(limit)
        environment["BA_INNER_LIVE_FIRST"] = str(int(live_first))
        if training is not None:
            csv = self.root / "training.csv"
            csv.write_text("x,y,class\n" + "".join(f"{x},{y},0\n" for x, y in training))
            command += ["-traincsv", str(csv)]
        result = subprocess.run(
            command,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertTrue(prefix.with_suffix(".out").exists(), result.stdout)
        stats = prefix.with_suffix(".out").read_text().strip().split(",")
        nodes = {}
        for line in prefix.with_suffix(".tree").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 8 and fields[1] in ("IN", "LN"):
                nodes[int(fields[0])] = fields
        return result.stdout, stats, nodes

    def assert_binary_partition(self, stats, nodes):
        self.assertEqual(int(stats[13]), 3)  # Root and the two valid states only.
        self.assertEqual(int(stats[8]), 2)
        self.assertEqual(float(nodes[0][5]), 0.5)
        for value in (0, 1):
            node = nodes[0]
            while node[1] == "IN":
                point = (value, 1 - value)
                goes_left = point[int(node[4])] <= float(node[5])
                node = nodes[int(node[2] if goes_left else node[3])]
            self.assertEqual(int(node[7]), value)
            self.assertEqual(int(node[8]), 1)

    def test_native_defaults_to_budgeted_extraction(self):
        stdout, _, _ = self.run_forest(objective=None, limit=None)
        self.assertIn("CappedCertifiedInnerApproximation", stdout)
        self.assertRegex(stdout, r"MIN CERTIFIED LEAVES:\s+1000000\b")

    def test_binary_type_collapses_equivalent_thresholds(self):
        _, stats, nodes = self.run_forest(binary_type=True)
        self.assertEqual(float(stats[11]), 2)
        self.assert_binary_partition(stats, nodes)

    def test_onehot_metadata_without_feature_types(self):
        _, stats, nodes = self.run_forest(onehot=True)
        self.assertEqual(float(stats[11]), 4)
        self.assert_binary_partition(stats, nodes)

    def test_continuous_thresholds_are_preserved(self):
        _, stats, _ = self.run_forest()
        self.assertEqual(float(stats[11]), 5)

    def test_objective_6_grid_is_unchanged(self):
        _, stats, _ = self.run_forest(binary_type=True, objective=6)
        self.assertEqual(float(stats[11]), 5)
        self.assertEqual(int(stats[13]), 3)

    @staticmethod
    def leaf_at(nodes, point):
        node = nodes[0]
        while node[1] == "IN":
            node = nodes[
                int(node[2] if point[int(node[4])] <= float(node[5]) else node[3])
            ]
        return node

    def test_training_count_prioritizes_occupied_region(self):
        _, _, nodes = self.run_forest(
            training=[(-1, 0), (1, 0), (1, 0)], live_first=True, limit=1
        )
        self.assertEqual(int(self.leaf_at(nodes, (1, 0))[8]), 1)
        self.assertEqual(int(self.leaf_at(nodes, (-1, 0))[8]), 0)
        self.assertEqual(sum(int(n[8]) for n in nodes.values() if n[1] == "LN"), 1)

    def test_empty_regions_follow_baseline(self):
        _, _, nodes = self.run_forest(training=[(2, 0)], live_first=True, limit=2)
        # After certifying the occupied right tail, baseline prefers the broad
        # left region; centroid exploration instead certifies the nearby interval.
        self.assertEqual(int(self.leaf_at(nodes, (-1, 0))[8]), 1)
        self.assertEqual(int(self.leaf_at(nodes, (0.4, 0))[8]), 0)

    def test_no_training_data_matches_baseline(self):
        _, baseline_stats, baseline = self.run_forest(limit=2)
        _, live_stats, live = self.run_forest(live_first=True, limit=2)
        self.assertEqual(baseline, live)
        self.assertEqual(baseline_stats[13], live_stats[13])

    def test_live_first_preserves_onehot_partition(self):
        _, stats, nodes = self.run_forest(
            onehot=True, training=[(0, 1), (1, 0)], live_first=True
        )
        self.assert_binary_partition(stats, nodes)
