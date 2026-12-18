from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from experiments.helpers import build_lire, query_lire
from experiments.parameters import (
    DATASET_ALIASES,
    DEFAULT_N_ESTIMATORS,
    METHOD_TIMEOUT_SECONDS,
    NPS_BA_TIMEOUT,
    NPS_DEPTHS,
    NPS_QUERIES,
    NPS_RESULTS_DIR,
    RF_N_JOBS,
    SEEDS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = Path(__file__).resolve().parent

from cfmaps import CFMapsGenerator
from cfmaps.utils._BAWrapper import BATreesAPI, certification_budget
from experiments.helpers import (
    get_feature_bounds_from_dataset,
    get_feature_data,
    get_hyper_rectangles_from_ba_tree,
    load_source_dataset_split,
    parse_onehot_groups,
    round_rf_thresholds,
)
from experiments.parameters import BA_DATASETS_DIR, BA_TREES_DIR, encoded_features

RESULT_SCHEMA_VERSION = 2
QUERY_COLUMNS = [
    "dataset",
    "dataset_code",
    "objective",
    "certification_limit",
    "seed",
    "n_estimators",
    "max_depth",
    "query_index",
    "test_index",
    "query_label",
    "target_label",
    "cf_valid",
    "cf_distance",
    "lower_bound",
    "upper_bound",
    "raw_uncertified_distance",
    "optimality_gap",
    "certified_optimal",
    "cf_time_seconds",
    "counterfactual",
    "query",
    "target_leaf_id",
    "nearest_uncertified_leaf_id",
    "lire_valid",
    "lire_distance",
    "lire_time_seconds",
    "lire_counterfactual",
    "lire_error",
    "cf_distance_minus_lire",
    "cf_over_lire_ratio",
]


def train_rf(
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    y_train: np.ndarray[Any, np.dtype[np.int64]],
    *,
    dataset: str,
    feature_types: list[str],
    n_estimators: int,
    max_depth: int,
    seed: int,
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=RF_N_JOBS,
    )
    model.fit(X_train, y_train)
    return round_rf_thresholds(
        model,
        feature_types=feature_types,
        encoded_features_str=encoded_features.get(dataset),
    )


def append_row(path: Path, row: dict[str, Any]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUERY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in QUERY_COLUMNS})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one CFMaps NPS reviewer-experiment job."
    )
    parser.add_argument("--dataset", choices=tuple(DATASET_ALIASES), required=True)
    parser.add_argument("--obj", type=int, choices=(6, 7), default=7)
    parser.add_argument("--certification-limit", type=int, help="Default 1000000 with --obj 7.")
    parser.add_argument("--trees", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument("--depth", type=int, choices=NPS_DEPTHS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--queries", type=int, default=NPS_QUERIES)
    parser.add_argument("--ba-timeout", type=int, default=NPS_BA_TIMEOUT)
    parser.add_argument("--method-timeout", type=int, default=METHOD_TIMEOUT_SECONDS)
    parser.add_argument("--results-dir", type=Path, default=NPS_RESULTS_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        args.certification_limit = certification_budget(args.obj, args.certification_limit)
    except ValueError as exc:
        parser.error(str(exc))
    if args.queries <= 0:
        parser.error("--queries must be positive")

    dataset = DATASET_ALIASES[args.dataset]
    limit_tag = f"_N{args.certification_limit}" if args.obj == 7 else ""
    run_id = (
        f"{args.dataset}_obj{args.obj}{limit_tag}_t{args.trees}"
        f"_d{args.depth}_s{args.seed}"
    )
    run_dir = args.results_dir.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    query_path = run_dir / "queries.csv"
    summary_path = run_dir / "summary.json"
    existing_schema = None
    if summary_path.exists():
        try:
            existing_schema = json.loads(summary_path.read_text(encoding="utf-8")).get(
                "schema_version"
            )
        except (OSError, ValueError):
            existing_schema = None
    if (
        summary_path.exists()
        and not args.force
        and existing_schema == RESULT_SCHEMA_VERSION
    ):
        print(f"SKIP completed schema-v{RESULT_SCHEMA_VERSION} job: {summary_path}")
        return
    if query_path.exists():
        query_path.unlink()

    total_start = time.perf_counter()
    (X_train, X_test, y_train, y_test), source_types, columns = (
        load_source_dataset_split(dataset, seed=args.seed)
    )
    typed_csv = BA_DATASETS_DIR / dataset / f"{dataset}.csv"
    feature_types, possible_values = get_feature_data(X_train, str(typed_csv))
    onehot_groups = parse_onehot_groups(encoded_features.get(dataset))

    rf_start = time.perf_counter()
    rf = train_rf(
        X_train,
        y_train,
        dataset=dataset,
        feature_types=source_types,
        n_estimators=args.trees,
        max_depth=args.depth,
        seed=args.seed,
    )
    rf_seconds = time.perf_counter() - rf_start
    joblib.dump(rf, run_dir / "random_forest.joblib")

    resource_id = run_id
    output_prefix = f"{dataset}.{run_id}"
    extraction_start = time.perf_counter()
    api = BATreesAPI(
        repo_dir=BA_TREES_DIR,
        experiment_number=1,
        resource_id=resource_id,
        objective=args.obj,
        auto_build=False,
        overwrite=True,
        include_objective_in_output_name=True,
        max_memory_gb=14.0,
    )
    api.prepare_resources(
        dataset_name=dataset,
        columns_names=columns,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        rf=rf,
        feature_types=source_types,
    )
    tree_path, extraction_log_path = api.run_ba_trees(
        dataset_name=dataset,
        experiment_index=1,
        objective=args.obj,
        seed=args.seed,
        max_trees=args.trees,
        output_prefix=output_prefix,
        encoded_features=encoded_features.get(dataset),
        resource_id=resource_id,
        certification_limit=args.certification_limit,
        progress_interval=1000 if args.obj == 7 else None,
        timeout_seconds=args.ba_timeout,
        max_memory_gb=14.0,
    )
    extraction_seconds = time.perf_counter() - extraction_start
    ba_tree = api._parse_ba_tree_file(tree_path)

    fmin, fmax = get_feature_bounds_from_dataset(np.vstack((X_train, X_test)))
    rectangles = get_hyper_rectangles_from_ba_tree(
        ba_tree, fmin, fmax, include_uncertified=True
    )
    certified_count = sum(
        int(rectangle.certified)
        for class_rectangles in rectangles
        for rectangle in class_rectangles
    )
    uncertified_count = sum(
        int(not rectangle.certified)
        for class_rectangles in rectangles
        for rectangle in class_rectangles
    )

    build_start = time.perf_counter()
    cfmaps = CFMapsGenerator(
        rectangles=rectangles,
        norm=1,
        feature_types=feature_types,
        feature_possible_values=possible_values,
        onehot_groups=onehot_groups,
    )
    cfmaps.train_kdtree()
    kdtree_seconds = time.perf_counter() - build_start

    lire, lire_metrics = build_lire(
        rf, X_train, feature_types, possible_values, onehot_groups
    )

    rng = np.random.default_rng(args.seed)
    sample_size = min(args.queries, len(X_test))
    test_indices = rng.choice(len(X_test), size=sample_size, replace=False)
    classes = [int(value) for value in rf.classes_]
    optimal_count = 0
    valid_count = 0
    query_times: list[float] = []
    gaps: list[float] = []
    lire_valid_count = 0
    lire_times: list[float] = []
    lire_distances: list[float] = []
    cf_minus_lire: list[float] = []
    for query_index, test_index in enumerate(test_indices, start=1):
        x = np.asarray(X_test[test_index], dtype=np.float64)
        query_label = int(rf.predict(x.reshape(1, -1))[0])
        targets = [label for label in classes if label != query_label]
        target_label = targets[(query_index - 1) % len(targets)]

        query_start = time.perf_counter()
        result = cfmaps.explain_with_bounds(x, desired_class=target_label)
        query_seconds = time.perf_counter() - query_start
        x_cf = np.asarray(result["counterfactual"], dtype=np.float64)
        valid = int(rf.predict(x_cf.reshape(1, -1))[0]) == target_label
        upper = float(result["upper_bound"])
        lower = float(result["lower_bound"])
        gap = upper - lower
        raw_uncertified_distance = float(result["raw_uncertified_distance"])

        if lire is None:
            lire_result = {
                "lire_valid": False,
                "lire_cost": float("inf"),
                "lire_explain_time": "",
                "lire_cf": None,
                "lire_error": lire_metrics.get("lire_build_error")
                or "LiRE build failed",
            }
        else:
            lire_result = query_lire(
                lire, x, target_label, rf, onehot_groups, args.method_timeout
            )
        lire_valid = bool(lire_result.get("lire_valid"))
        lire_distance = float(lire_result.get("lire_cost", float("inf")))
        lire_time = lire_result.get("lire_explain_time", "")
        distance_difference: float | str = ""
        distance_ratio: float | str = ""
        if lire_valid and np.isfinite(lire_distance):
            distance_difference = upper - lire_distance
            distance_ratio = (
                upper / lire_distance
                if lire_distance > 1e-12
                else (1.0 if upper <= 1e-12 else float("inf"))
            )
            lire_valid_count += 1
            lire_distances.append(lire_distance)
            cf_minus_lire.append(float(distance_difference))
            if lire_time != "":
                lire_times.append(float(lire_time))
        valid_count += int(valid)
        optimal_count += int(result["certified_optimal"])
        query_times.append(query_seconds)
        gaps.append(gap)
        append_row(
            query_path,
            {
                "dataset": dataset,
                "dataset_code": args.dataset,
                "objective": args.obj,
                "certification_limit": args.certification_limit or "",
                "seed": args.seed,
                "n_estimators": args.trees,
                "max_depth": args.depth,
                "query_index": query_index,
                "test_index": int(test_index),
                "query_label": query_label,
                "target_label": target_label,
                "cf_valid": valid,
                "cf_distance": upper,
                "lower_bound": lower,
                "upper_bound": upper,
                "raw_uncertified_distance": raw_uncertified_distance,
                "optimality_gap": gap,
                "certified_optimal": result["certified_optimal"],
                "cf_time_seconds": query_seconds,
                "counterfactual": json.dumps(x_cf.tolist()),
                "query": json.dumps(x.tolist()),
                "target_leaf_id": result["target_leaf_id"],
                "nearest_uncertified_leaf_id": result["nearest_uncertified_leaf_id"],
                "lire_valid": lire_valid,
                "lire_distance": lire_distance,
                "lire_time_seconds": lire_time,
                "lire_counterfactual": json.dumps(lire_result.get("lire_cf")),
                "lire_error": lire_result.get("lire_error") or "",
                "cf_distance_minus_lire": distance_difference,
                "cf_over_lire_ratio": distance_ratio,
            },
        )

    summary = {
        "status": "complete",
        "schema_version": RESULT_SCHEMA_VERSION,
        "run_id": run_id,
        "dataset": dataset,
        "dataset_code": args.dataset,
        "objective": args.obj,
        "certification_limit": args.certification_limit,
        "norm": 1,
        "n_estimators": args.trees,
        "max_depth": args.depth,
        "seed": args.seed,
        "test_queries": sample_size,
        "valid_counterfactuals": valid_count,
        "certified_optimal_queries": optimal_count,
        "certified_regions": certified_count,
        "uncertified_regions": uncertified_count,
        "rf_train_seconds": rf_seconds,
        "ba_extraction_seconds": extraction_seconds,
        "kdtree_build_seconds": kdtree_seconds,
        "lire_build_seconds": lire_metrics.get("lire_build_time"),
        "lire_build_error": lire_metrics.get("lire_build_error"),
        "lire_regions": lire_metrics.get("lire_n_regions"),
        "lire_valid_counterfactuals": lire_valid_count,
        "mean_cf_seconds": float(np.mean(query_times)),
        "median_cf_seconds": float(np.median(query_times)),
        "mean_optimality_gap": float(np.mean(gaps)),
        "mean_lire_seconds": float(np.mean(lire_times)) if lire_times else None,
        "median_lire_seconds": float(np.median(lire_times)) if lire_times else None,
        "mean_lire_distance": (
            float(np.mean(lire_distances)) if lire_distances else None
        ),
        "mean_cf_distance_minus_lire": (
            float(np.mean(cf_minus_lire)) if cf_minus_lire else None
        ),
        "total_seconds": time.perf_counter() - total_start,
        "tree_path": str(tree_path),
        "extraction_log_path": str(extraction_log_path),
        "query_log_path": str(query_path),
        "host": platform.node(),
        "python": sys.version,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
