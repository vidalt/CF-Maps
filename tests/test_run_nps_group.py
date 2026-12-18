import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import joblib

from experiments import NPSExperiment as nps
from experiments import resume_nps_eece as eece
from experiments import resume_nps_lire as lire
from experiments import run_nps_group as launcher

NS = vars(launcher)


def rows(query="[0.0, 1.0]", cf=9):
    return [
        dict(
            query=query,
            target_label=1,
            cf_distance=cf,
            lire_valid=True,
            lire_distance=2.0,
            lire_time_seconds=0.1,
            lire_counterfactual="[1.0, 0.0]",
            lire_error="",
            eece_valid=True,
            eece_rf_valid=True,
            eece_feasible=True,
            eece_distance=4.0,
            eece_time_seconds=0.2,
            eece_counterfactual="[1.0, 0.0]",
            eece_error="",
        )
    ]


def write_rows(path, values):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def run_id(obj, limit=None):
    return f"CP_obj{obj}" + (f"_N{limit}" if limit else "") + "_t200_d10_s5"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = Path.cwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        self.root = Path("experiments/results/nps").resolve()
        self.root.mkdir(parents=True)
        self.calls = []
        self.recovery = []
        self.fail_limit = None
        self.model = {"forest": "same"}
        self.query = "[0.0, 1.0]"
        self.specs = [(6, None), (7, 10000), (7, 100000), (7, 1000000)]

    def existing(self, *, bad_eece=False):
        for obj, limit in self.specs:
            d = self.root / run_id(obj, limit)
            d.mkdir()
            summary = dict(
                status="complete",
                schema_version=2,
                run_id=d.name,
                dataset=nps.DATASET_ALIASES["CP"],
                n_estimators=200,
                max_depth=10,
                seed=5,
                query_log_path=str(d / "queries.csv"),
                lire_build_seconds=7.0,
                lire_build_error=None,
                lire_valid_counterfactuals=1,
                lire_regions=9,
                eece_build_seconds=8.0,
                eece_build_error="failed" if bad_eece else None,
                sentinel="old",
            )
            (d / "summary.json").write_text(json.dumps(summary))
            write_rows(d / "queries.csv", rows())
            joblib.dump({"forest": "same"}, d / "random_forest.joblib")

    def fake_nps(self):
        opts = dict(zip(sys.argv[1::2], sys.argv[2::2]))
        # --force is the final flag, so parse it separately.
        obj = int(opts["--obj"])
        limit = int(opts["--certification-limit"]) if obj == 7 else None
        self.calls.append((obj, limit, "--force" in sys.argv))
        if limit == self.fail_limit and self.fail_limit is not None:
            raise RuntimeError("intentional extraction failure")
        d = Path(opts["--results-dir"]) / run_id(obj, limit)
        d.mkdir()
        _, metrics = nps.build_lire(None)
        self.assertIn("Deferred", metrics["lire_build_error"])
        summary = dict(
            status="complete",
            schema_version=2,
            run_id=d.name,
            dataset=nps.DATASET_ALIASES["CP"],
            n_estimators=200,
            max_depth=10,
            seed=5,
            query_log_path=str(d / "queries.csv"),
            lire_build_error=metrics["lire_build_error"],
            lire_valid_counterfactuals=0,
        )
        (d / "summary.json").write_text(json.dumps(summary))
        write_rows(d / "queries.csv", rows(self.query, 3))
        joblib.dump(self.model, d / "random_forest.joblib")
        print(json.dumps(summary, indent=2))

    def recover(self, method, key, pending, *args):
        self.recovery.append((method, len(pending)))
        for path, summary in pending:
            rr = NS["read_rows"](path.with_name("queries.csv"))
            answers = NS["cached_answers"](method, rr)
            if method == "lire":
                lire.update_run(
                    path,
                    summary,
                    answers,
                    dict(lire_build_time=7, lire_build_error=None, lire_n_regions=9),
                )
            else:
                eece.update_run(
                    path,
                    summary,
                    answers,
                    dict(eece_build_seconds=8, eece_build_error=None),
                )

    def execute(self):
        with (
            patch.object(nps, "main", self.fake_nps),
            patch.object(nps, "build_lire", nps.build_lire),
            patch.object(nps, "BATreesAPI", nps.BATreesAPI),
            patch.object(lire, "process_group", lambda *a: self.recover("lire", *a)),
            patch.object(eece, "process_group", lambda *a: self.recover("eece", *a)),
            patch.dict(
                NS,
                {
                    "_load_upstream_class": lambda: object,
                    "forest_fingerprint": joblib.hash,
                },
            ),
            patch.dict(os.environ, {}, clear=False),
            patch.object(
                sys,
                "argv",
                [
                    "experiments.run_nps_group.py",
                    "--dataset",
                    "CP",
                    "--trees",
                    "200",
                    "--depth",
                    "10",
                    "--seed",
                    "5",
                    "--results-dir",
                    str(self.root),
                ],
            ),
            patch("sys.stdout", new_callable=io.StringIO) as output,
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            try:
                NS["main"]()
            finally:
                self.log = output.getvalue()

    def test_existing_baselines_reused_and_only_heuristic_forced(self):
        self.existing()
        original = (self.root / run_id(6) / "summary.json").read_bytes()
        self.execute()
        self.assertEqual(self.calls, [(7, n, True) for n in (10000, 100000, 1000000)])
        self.assertEqual(self.recovery, [])
        self.assertEqual(
            (self.root / run_id(6) / "summary.json").read_bytes(), original
        )
        for n in (10000, 100000, 1000000):
            p = self.root / run_id(7, n)
            s = json.loads((p / "summary.json").read_text())
            self.assertTrue(s["ba_inner_live_first"])
            self.assertEqual(s["mean_cf_distance_minus_lire"], 1.0)
            self.assertEqual(s["mean_eece_distance"], 4.0)
            self.assertEqual(s["query_log_path"], str(p / "queries.csv"))
            self.assertNotIn("sentinel", s)

    def test_fresh_group_builds_each_baseline_once(self):
        self.execute()
        self.assertEqual(
            self.calls,
            [(6, None, False)] + [(7, n, True) for n in (10000, 100000, 1000000)],
        )
        self.assertEqual(self.recovery, [("lire", 4), ("eece", 4)])

    def test_changed_forest_does_not_reuse_old_answers(self):
        self.existing()
        self.model = {"forest": "changed"}
        self.execute()
        self.assertEqual(self.recovery, [("lire", 3), ("eece", 3)])

    def test_changed_queries_do_not_reuse_old_answers(self):
        self.existing()
        self.query = "[1.0, 1.0]"
        self.execute()
        self.assertEqual(self.recovery, [("lire", 3), ("eece", 3)])

    def test_failed_eece_retried_without_repeating_lire(self):
        self.existing(bad_eece=True)
        self.execute()
        self.assertEqual(self.recovery, [("eece", 4)])

    def test_failed_heuristic_preserves_previous_results_and_continues(self):
        self.existing()
        self.fail_limit = 100000
        p = self.root / run_id(7, 100000)
        old = {f.name: f.read_bytes() for f in p.iterdir()}
        with self.assertRaises(SystemExit):
            self.execute()
        self.assertEqual(old, {f.name: f.read_bytes() for f in p.iterdir()})
        self.assertEqual(len(self.calls), 3)
        self.assertFalse(list(self.root.glob(".nps-stage-*")))

    def test_different_forests_are_separate_recovery_groups(self):
        self.existing(bad_eece=True)
        self.model = {"forest": "changed"}
        self.execute()
        self.assertEqual(self.recovery, [("lire", 3), ("eece", 1), ("eece", 3)])

    def test_logged_summaries_reference_published_results(self):
        from experiments.summarize_nps_results import latest_slurm_summaries

        self.existing()
        self.execute()
        logs = self.root / "slurm"
        logs.mkdir()
        (logs / "99999_0.out").write_text(self.log)
        logged = latest_slurm_summaries(self.root)
        self.assertEqual(len(logged), 3)
        for run, (_, _, summary) in logged.items():
            self.assertEqual(
                summary["query_log_path"], str(self.root / run / "queries.csv")
            )
            self.assertEqual(summary["lire_build_error"], None)

    def test_forest_fingerprint_ignores_padding_but_tracks_thresholds(self):
        import copy

        import numpy as np
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=2, random_state=1).fit(
            [[0], [1], [2], [3]], [0, 0, 1, 1]
        )
        clone = copy.deepcopy(model)
        for estimator in clone.estimators_:
            state = estimator.tree_.__getstate__()
            nodes = state["nodes"]
            padded = np.ndarray(
                nodes.shape, dtype=nodes.dtype, buffer=bytearray([165] * nodes.nbytes)
            )
            for name in nodes.dtype.names:
                padded[name] = nodes[name]
            state["nodes"] = padded
            estimator.tree_.__setstate__(state)
        self.assertEqual(
            launcher.forest_fingerprint(model), launcher.forest_fingerprint(clone)
        )
        clone.estimators_[0].tree_.threshold[0] += 1
        self.assertNotEqual(
            launcher.forest_fingerprint(model), launcher.forest_fingerprint(clone)
        )

    def test_main_launcher_resumes_all_methods_including_eece(self):
        from experiments.Benchmarks import build_config, build_parser

        shell_root = Path(self.tmp.name) / "main-launcher"
        shell_root.mkdir()
        log = shell_root / "commands.jsonl"
        python = shell_root / "python"
        python.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "with open(os.environ['LAUNCHER_TEST_LOG'], 'a') as handle:\n"
            "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if sys.argv[1] == '-c':\n"
            "    print(2)\n"
        )
        python.chmod(0o755)
        subprocess.run(
            ["bash", str(ROOT / "run_all_experiments.sh")],
            check=True,
            env={**os.environ, "PYTHON": str(python), "LAUNCHER_TEST_LOG": str(log)},
        )
        commands = [json.loads(line) for line in log.read_text().splitlines()]
        expected = []
        for experiment in ("1", "2"):
            expected.extend(
                [
                    ["-m", "experiments.BAExperiments", "--experiment", experiment, "--obj", "6"],
                    [
                        "-m",
                        "experiments.Benchmarks",
                        "--experiment",
                        experiment,
                        "--resume",
                    ],
                ]
            )
        expected.extend(
            [
                ["-m", "experiments.cfmap", "--experiment", experiment]
                for experiment in ("1", "2")
            ]
        )
        self.assertIn("gp.Env()", commands[0][1])
        self.assertEqual(commands[3:], expected)
        for command in commands:
            if command[:2] == ["-m", "experiments.Benchmarks"]:
                args = build_parser().parse_args(command[2:])
                self.assertTrue(args.resume)
                self.assertEqual(
                    set(build_config(args).methods),
                    {"mip", "cfmaps", "ftweak", "lire", "dice", "eece"},
                )

    def test_grid_has_all_five_seeds_for_every_configuration(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "experiments.grid"],
            text=True,
            cwd=ROOT,
        )
        grid = list(csv.DictReader(io.StringIO(output), delimiter="\t"))
        self.assertEqual(len(grid), 150)
        seen = {}
        for row in grid:
            key = (row["dataset"], int(row["trees"]), int(row["depth"]))
            seen.setdefault(key, set()).add(int(row["seed"]))
        self.assertEqual(len(seen), 30)
        self.assertTrue(all(seeds == {1, 2, 3, 4, 5} for seeds in seen.values()))
        self.assertEqual(
            {(t, d) for _, t, d in seen},
            {(100, 8), (100, 10), (100, 12), (200, 10), (500, 10), (1000, 10)},
        )


if __name__ == "__main__":
    unittest.main()
