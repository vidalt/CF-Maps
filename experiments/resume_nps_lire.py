from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from experiments.parameters import METHOD_TIMEOUT_SECONDS, NPS_RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = Path(__file__).resolve().parent

from experiments.helpers import (
    build_lire,
    get_feature_data,
    load_source_dataset_split,
    parse_onehot_groups,
    query_lire,
)
from experiments.parameters import BA_DATASETS_DIR, encoded_features

GroupKey = tuple[str, int, int, int]


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def needs_lire(summary: dict[str, Any], force: bool) -> bool:
    if force:
        return True
    return bool(
        summary.get("lire_build_error")
        or summary.get("lire_valid_counterfactuals") in (None, 0)
        or summary.get("lire_resume_status") == "failed"
    )


def shard_for_group(key: GroupKey, shard_count: int) -> int:
    encoded = "|".join(map(str, key)).encode("utf-8")
    return zlib.crc32(encoded) % shard_count


def discover_groups(
    results_dir: Path, force: bool
) -> dict[GroupKey, list[tuple[Path, dict[str, Any]]]]:
    groups: dict[GroupKey, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for summary_path in sorted(results_dir.glob("*/summary.json")):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"WARNING cannot read {summary_path}: {exc}", flush=True)
            continue
        if summary.get("status") != "complete" or not needs_lire(summary, force):
            continue
        key = (
            str(summary["dataset"]),
            int(summary["n_estimators"]),
            int(summary["max_depth"]),
            int(summary["seed"]),
        )
        groups[key].append((summary_path, summary))
    return groups


def resolve_query_path(summary_path: Path, summary: dict[str, Any]) -> Path:
    local_path = summary_path.with_name("queries.csv")
    recorded = Path(summary.get("query_log_path") or local_path)
    return local_path if local_path.exists() else recorded


def read_query_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_query_rows(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    temporary = path.with_suffix(path.suffix + ".lire.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fieldnames} for row in rows
        )
    temporary.replace(path)


def update_run(
    summary_path: Path,
    summary: dict[str, Any],
    answers: dict[tuple[str, int], dict[str, Any]],
    lire_metrics: dict[str, Any],
) -> None:
    query_path = resolve_query_path(summary_path, summary)
    if not query_path.exists():
        raise FileNotFoundError(f"Missing query log: {query_path}")
    fieldnames, rows = read_query_rows(query_path)
    required_fields = [
        "lire_valid",
        "lire_distance",
        "lire_time_seconds",
        "lire_counterfactual",
        "lire_error",
        "cf_distance_minus_lire",
        "cf_over_lire_ratio",
    ]
    for field in required_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    lire_times: list[float] = []
    lire_distances: list[float] = []
    differences: list[float] = []
    valid_count = 0
    for row in rows:
        key = (row["query"], int(row["target_label"]))
        result = answers[key]
        valid = bool(result["lire_valid"])
        distance = float(result["lire_cost"])
        elapsed = float(result["lire_explain_time"])
        row.update(
            {
                "lire_valid": valid,
                "lire_distance": distance,
                "lire_time_seconds": elapsed,
                "lire_counterfactual": json.dumps(result.get("lire_cf")),
                "lire_error": result.get("lire_error") or "",
                "cf_distance_minus_lire": "",
                "cf_over_lire_ratio": "",
            }
        )
        if valid and math.isfinite(distance):
            cf_distance = float(row["cf_distance"])
            difference = cf_distance - distance
            ratio = (
                cf_distance / distance
                if distance > 1e-12
                else (1.0 if cf_distance <= 1e-12 else float("inf"))
            )
            row["cf_distance_minus_lire"] = difference
            row["cf_over_lire_ratio"] = ratio
            valid_count += 1
            lire_times.append(elapsed)
            lire_distances.append(distance)
            differences.append(difference)

    write_query_rows(query_path, fieldnames, rows)
    summary.update(
        {
            "lire_build_seconds": lire_metrics.get("lire_build_time"),
            "lire_build_error": lire_metrics.get("lire_build_error"),
            "lire_regions": lire_metrics.get("lire_n_regions"),
            "lire_valid_counterfactuals": valid_count,
            "mean_lire_seconds": mean(lire_times),
            "median_lire_seconds": median(lire_times),
            "mean_lire_distance": mean(lire_distances),
            "mean_cf_distance_minus_lire": mean(differences),
            "lire_resume_status": "complete",
            "lire_resumed_at_unix": time.time(),
            "query_log_path": str(query_path),
        }
    )
    temporary = summary_path.with_suffix(".json.lire.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)


def process_group(
    key: GroupKey,
    runs: list[tuple[Path, dict[str, Any]]],
    method_timeout: int,
) -> None:
    dataset, n_estimators, max_depth, seed = key
    print(
        f"GROUP dataset={dataset} trees={n_estimators} depth={max_depth} "
        f"seed={seed} runs={len(runs)}",
        flush=True,
    )
    (X_train, _X_test, _y_train, _y_test), _source_types, _columns = (
        load_source_dataset_split(dataset, seed=seed)
    )
    typed_path = BA_DATASETS_DIR / dataset / f"{dataset}.csv"
    feature_types, possible_values = get_feature_data(X_train, str(typed_path))
    onehot_groups = parse_onehot_groups(encoded_features.get(dataset))

    model_path = next(
        (
            summary_path.with_name("random_forest.joblib")
            for summary_path, _summary in runs
            if summary_path.with_name("random_forest.joblib").exists()
        ),
        None,
    )
    if model_path is None:
        raise FileNotFoundError(f"No saved RF found for group {key}")
    rf = joblib.load(model_path)
    lire, metrics = build_lire(
        rf, X_train, feature_types, possible_values, onehot_groups
    )
    if lire is None:
        raise RuntimeError(metrics.get("lire_build_error") or "LiRE build failed")

    unique_queries: dict[tuple[str, int], np.ndarray[Any, np.dtype[np.float64]]] = {}
    for summary_path, summary in runs:
        query_path = resolve_query_path(summary_path, summary)
        _fields, rows = read_query_rows(query_path)
        for row in rows:
            query_text = row["query"]
            unique_queries[(query_text, int(row["target_label"]))] = np.asarray(
                json.loads(query_text), dtype=np.float64
            )

    answers: dict[tuple[str, int], dict[str, Any]] = {}
    for index, (query_key, query) in enumerate(unique_queries.items(), start=1):
        answers[query_key] = query_lire(
            lire, query, query_key[1], rf, onehot_groups, method_timeout
        )
        if index == 1 or index % 25 == 0:
            print(f"  LiRE queries {index}/{len(unique_queries)}", flush=True)

    for summary_path, summary in runs:
        update_run(summary_path, summary, answers, metrics)
        print(f"  updated {summary.get('run_id')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume only failed/missing LiRE portions of NPS experiments."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=NPS_RESULTS_DIR,
    )
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--method-timeout", type=int, default=METHOD_TIMEOUT_SECONDS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= shard-index < shard-count.")

    groups = discover_groups(args.results_dir.resolve(), args.force)
    selected = [
        (key, groups[key])
        for key in sorted(groups)
        if shard_for_group(key, args.shard_count) == args.shard_index
    ]
    print(
        f"Discovered {len(groups)} RF groups; shard {args.shard_index}/"
        f"{args.shard_count} will process {len(selected)}.",
        flush=True,
    )
    failures = 0
    for key, runs in selected:
        try:
            process_group(key, runs, args.method_timeout)
        except Exception as exc:
            failures += 1
            print(f"ERROR group={key}: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"{failures} LiRE group(s) failed.")


if __name__ == "__main__":
    main()
