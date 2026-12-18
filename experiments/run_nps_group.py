"""Run one NPS forest/seed group with fresh live-first heuristic results.

Keep completed objective-6 results, reuse matching LiRE/EECE answers, and build
missing baselines once per saved forest across the four CF-Maps runs.
"""

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import contextlib
import csv
import gc
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import joblib
import numpy as np

from experiments.parameters import (
    METHOD_TIMEOUT_SECONDS,
    NPS_BA_TIMEOUT,
    NPS_DEPTHS,
    NPS_OBJECTIVE_BUDGETS,
    NPS_QUERIES,
    NPS_RESULTS_DIR,
    SEEDS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
from experiments import NPSExperiment as nps
from experiments import resume_nps_eece as eece

# Import recovery functions before replacing NPS's inline LiRE build. They keep
# the real builder and can run LiRE once for all missing budgets in this group.
from experiments import resume_nps_lire as lire
from experiments.eece_adapter import _load_upstream_class


class ProgressOnly:
    """Do not log a complete summary until its staged files are published."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        if text.startswith("{"):
            try:
                value = json.loads(text)
                if (
                    isinstance(value, dict)
                    and value.get("status") == "complete"
                    and value.get("run_id")
                ):
                    return len(text)
            except ValueError:
                pass
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()


def forest_fingerprint(model):
    # Hash learned fields, not pickled Tree objects: structured node arrays
    # contain padding bytes that can differ for otherwise identical forests.
    trees = []
    for estimator in model.estimators_:
        state = estimator.tree_.__getstate__()
        nodes = state["nodes"]
        fields = [
            (name, np.ascontiguousarray(nodes[name])) for name in nodes.dtype.names
        ]
        trees.append((fields, np.ascontiguousarray(state["values"])))
    return joblib.hash((model.n_features_in_, model.classes_, trees))


def load_summary(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def query_key(row):
    return row["query"], int(row["target_label"])


def boolean(value):
    return str(value).lower() == "true"


def cached_answers(method, rows):
    if method == "lire":
        return {
            query_key(r): dict(
                lire_valid=boolean(r["lire_valid"]),
                lire_cost=float(r["lire_distance"]),
                lire_explain_time=float(r["lire_time_seconds"] or 0),
                lire_cf=json.loads(r["lire_counterfactual"]),
                lire_error=r.get("lire_error", ""),
            )
            for r in rows
        }
    return {
        query_key(r): dict(
            eece_valid=boolean(r["eece_valid"]),
            eece_rf_valid=boolean(r["eece_rf_valid"]),
            eece_feasible=boolean(r["eece_feasible"]),
            eece_distance=float(r["eece_distance"]),
            eece_time_seconds=float(r["eece_time_seconds"]),
            eece_counterfactual=json.loads(r["eece_counterfactual"]),
            eece_error=r.get("eece_error", ""),
        )
        for r in rows
    }


def restore_baselines(summary_path, cache):
    summary = load_summary(summary_path)
    forest_hash = forest_fingerprint(
        joblib.load(summary_path.with_name("random_forest.joblib"))
    )
    keys = {query_key(r) for r in read_rows(summary_path.with_name("queries.csv"))}
    for method, recovery, needs in (
        ("lire", lire, lire.needs_lire),
        ("eece", eece, eece.needs_eece),
    ):
        for old, rows, old_hash in cache:
            if old_hash != forest_hash or needs(old, False):
                continue
            try:
                answers = cached_answers(method, rows)
                if not keys.issubset(answers):
                    continue
            except (KeyError, TypeError, ValueError):
                continue  # Incomplete old results are recomputed in recovery.
            if method == "lire":
                metrics = dict(
                    lire_build_time=old.get("lire_build_seconds"),
                    lire_build_error=None,
                    lire_n_regions=old.get("lire_regions"),
                )
            else:
                metrics = {k: v for k, v in old.items() if k.startswith("eece_")}
            # These helpers recompute CF-minus-LiRE using the NEW CF distances.
            recovery.update_run(summary_path, summary, answers, metrics)
            summary[f"{method}_reused_from"] = old["run_id"]
            print(f"REUSE {method}: {old['run_id']} -> {summary['run_id']}", flush=True)
            break
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(nps.DATASET_ALIASES), required=True)
    parser.add_argument("--trees", type=int, required=True)
    parser.add_argument("--depth", type=int, choices=NPS_DEPTHS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--queries", type=int, default=NPS_QUERIES)
    parser.add_argument("--results-dir", type=Path, default=NPS_RESULTS_DIR)
    parser.add_argument("--ba-timeout", type=int, default=NPS_BA_TIMEOUT)
    parser.add_argument("--method-timeout", type=int, default=METHOD_TIMEOUT_SECONDS)
    args = parser.parse_args()
    if min(args.trees, args.queries, args.ba_timeout, args.method_timeout) <= 0:
        parser.error("Trees, queries and timeouts must be positive.")
    code, trees, depth, seed = args.dataset, args.trees, args.depth, args.seed
    os.environ["BA_INNER_LIVE_FIRST"] = "1"
    os.environ["BA_KPATH"] = "1"
    key = (nps.DATASET_ALIASES[code], trees, depth, seed)
    results = args.results_dir.resolve()
    results.mkdir(parents=True, exist_ok=True)
    # Check the upstream installation before spending hours on CF experiments.
    _load_upstream_class()
    runs = []
    for objective, limit in NPS_OBJECTIVE_BUDGETS:
        tag = f"_N{limit}" if limit else ""
        run_id = f"{code}_obj{objective}{tag}_t{trees}_d{depth}_s{seed}"
        runs.append((objective, limit, results / run_id))

    cache = []
    for _, _, folder in runs:
        summary = load_summary(folder / "summary.json")
        if summary.get("status") == "complete":
            try:
                cache.append(
                    (
                        summary,
                        read_rows(folder / "queries.csv"),
                        forest_fingerprint(
                            joblib.load(folder / "random_forest.joblib")
                        ),
                    )
                )
            except (OSError, ValueError, EOFError):
                print(f"No usable baseline cache in {folder}", flush=True)

    # Defer LiRE to one shared recovery pass; saved answers are restored first.
    nps.build_lire = lambda *args, **kwargs: (
        None,
        {
            "lire_build_time": None,
            "lire_n_regions": None,
            "lire_build_error": "Deferred to the grouped LiRE recovery pass",
        },
    )
    original_api = nps.BATreesAPI
    token = f"livefirst_{os.environ.get('SLURM_JOB_ID', 'local')}_{time.time_ns()}"

    class IsolatedOutputs(original_api):
        def run_ba_trees(self, *args, **kwargs):
            # A failed rerun must not overwrite the previous run's BA tree/log.
            kwargs["output_prefix"] += f".{token}"
            return super().run_ba_trees(*args, **kwargs)

    nps.BATreesAPI = IsolatedOutputs
    failures = []
    failed_runs = set()
    for objective, limit, destination in runs:
        old = load_summary(destination / "summary.json")
        if (
            objective == 6
            and old.get("status") == "complete"
            and (destination / "queries.csv").exists()
        ):
            print(f"SKIP existing objective 6: {destination.name}", flush=True)
            continue
        try:
            # Publish only successful runs. Failed retries leave old files intact.
            with tempfile.TemporaryDirectory(
                prefix=".nps-stage-", dir=results
            ) as staging:
                sys.argv = [
                    "NPSExperiment.py",
                    "--dataset",
                    code,
                    "--obj",
                    str(objective),
                    "--trees",
                    str(trees),
                    "--depth",
                    str(depth),
                    "--seed",
                    str(seed),
                    "--queries",
                    str(args.queries),
                    "--results-dir",
                    staging,
                    "--ba-timeout",
                    str(args.ba_timeout),
                    "--method-timeout",
                    str(args.method_timeout),
                ]
                if objective == 7:
                    sys.argv += ["--certification-limit", str(limit), "--force"]
                with contextlib.redirect_stdout(ProgressOnly(sys.stdout)):
                    nps.main()
                staged = Path(staging) / destination.name
                summary_path = staged / "summary.json"
                restore_baselines(summary_path, cache)
                summary = load_summary(summary_path)
                summary["query_log_path"] = str(destination / "queries.csv")
                if objective == 7:
                    summary["inner_exploration"] = "live-first-baseline"
                    summary["ba_inner_live_first"] = True
                summary_path.write_text(json.dumps(summary, indent=2) + "\n")
                destination.mkdir(parents=True, exist_ok=True)
                for path in staged.iterdir():
                    if path.name != "summary.json":
                        path.replace(destination / path.name)
                summary_path.replace(destination / "summary.json")
                print(f"PUBLISHED {destination.name}", flush=True)
                print(json.dumps(summary, indent=2), flush=True)
        except Exception:
            failures.append(destination.name)
            failed_runs.add(destination)
            traceback.print_exc()
        finally:
            gc.collect()

    # Reuse saved RFs and queries: no BA extraction in these recovery passes.
    # Hash subgroups prevent sharing answers between different saved forests.
    for method, recovery, needs in (
        ("lire", lire, lire.needs_lire),
        ("eece", eece, eece.needs_eece),
    ):
        groups = {}
        for _, _, folder in runs:
            path = folder / "summary.json"
            summary = load_summary(path)
            if (
                folder in failed_runs
                or summary.get("status") != "complete"
                or not needs(summary, False)
            ):
                continue
            try:
                fingerprint = forest_fingerprint(
                    joblib.load(folder / "random_forest.joblib")
                )
                groups.setdefault(fingerprint, []).append((path, summary))
            except Exception:
                failures.append(f"{method}: {folder.name}")
                traceback.print_exc()
        for pending in groups.values():
            try:
                if method == "lire":
                    recovery.process_group(key, pending, args.method_timeout)
                else:
                    recovery.process_group(key, pending)
            except Exception:
                failures.append(f"{method}: {[s['run_id'] for _, s in pending]}")
                traceback.print_exc()
            finally:
                gc.collect()
    if failures:
        raise SystemExit(
            f"Failed runs/methods (others were still attempted): {failures}"
        )
    print(f"COMPLETE forest group {key}", flush=True)


if __name__ == "__main__":
    main()
