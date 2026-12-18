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

from experiments.parameters import NPS_RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = Path(__file__).resolve().parent

from experiments.eece_adapter import build_eece, query_eece
from experiments.helpers import (
    get_feature_data,
    l1_cost,
    load_source_dataset_split,
    parse_onehot_groups,
)
from experiments.parameters import BA_DATASETS_DIR, encoded_features

GroupKey = tuple[str, int, int, int]


def needs_eece(summary: dict[str, Any], force: bool) -> bool:
    if force:
        return True
    return bool(
        "eece_build_seconds" not in summary
        or summary.get("eece_build_error")
        or summary.get("eece_resume_status") == "failed"
    )


def shard_for_group(key: GroupKey, shard_count: int) -> int:
    return zlib.crc32("|".join(map(str, key)).encode("utf-8")) % shard_count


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
        if summary.get("status") != "complete" or not needs_eece(summary, force):
            continue
        key = (
            str(summary["dataset"]),
            int(summary["n_estimators"]),
            int(summary["max_depth"]),
            int(summary["seed"]),
        )
        groups[key].append((summary_path, summary))
    return groups


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_rows(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".eece.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fields} for row in rows
        )
    temporary.replace(path)


def finite_values(values: list[Any]) -> list[float]:
    result: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result.append(number)
    return result


def update_run(
    summary_path: Path,
    summary: dict[str, Any],
    answers: dict[tuple[str, int], dict[str, Any]],
    build_metrics: dict[str, Any],
) -> None:
    query_path = summary_path.with_name("queries.csv")
    fields, rows = read_rows(query_path)
    required = [
        "eece_valid",
        "eece_rf_valid",
        "eece_feasible",
        "eece_distance",
        "eece_time_seconds",
        "eece_counterfactual",
        "eece_error",
    ]
    for field in required:
        if field not in fields:
            fields.append(field)

    for row in rows:
        answer = answers[(row["query"], int(row["target_label"]))]
        row.update(
            {
                "eece_valid": answer["eece_valid"],
                "eece_rf_valid": answer["eece_rf_valid"],
                "eece_feasible": answer["eece_feasible"],
                "eece_distance": answer["eece_distance"],
                "eece_time_seconds": answer["eece_time_seconds"],
                "eece_counterfactual": json.dumps(answer["eece_counterfactual"]),
                "eece_error": answer["eece_error"],
            }
        )
    write_rows(query_path, fields, rows)

    valid_rows = [row for row in rows if str(row["eece_valid"]).lower() == "true"]
    valid_distances = finite_values([row["eece_distance"] for row in valid_rows])
    all_times = finite_values([row["eece_time_seconds"] for row in rows])
    summary.update(
        {
            **build_metrics,
            "eece_valid_counterfactuals": len(valid_rows),
            "eece_rf_valid_counterfactuals": sum(
                str(row["eece_rf_valid"]).lower() == "true" for row in rows
            ),
            "eece_feasible_counterfactuals": sum(
                str(row["eece_feasible"]).lower() == "true" for row in rows
            ),
            "mean_eece_seconds": (float(np.mean(all_times)) if all_times else None),
            "median_eece_seconds": (float(np.median(all_times)) if all_times else None),
            "mean_eece_distance": (
                float(np.mean(valid_distances)) if valid_distances else None
            ),
            "eece_resume_status": "complete",
            "eece_resumed_at_unix": time.time(),
            "query_log_path": str(query_path),
        }
    )
    temporary = summary_path.with_suffix(".json.eece.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_path)


def process_group(
    key: GroupKey,
    runs: list[tuple[Path, dict[str, Any]]],
) -> None:
    dataset, n_estimators, max_depth, seed = key
    print(
        f"GROUP dataset={dataset} trees={n_estimators} depth={max_depth} "
        f"seed={seed} runs={len(runs)}",
        flush=True,
    )
    (X_train, X_test, _y_train, _y_test), _source_types, columns = (
        load_source_dataset_split(dataset, seed=seed)
    )
    typed_path = BA_DATASETS_DIR / dataset / f"{dataset}.csv"
    feature_types, possible_values = get_feature_data(X_train, str(typed_path))
    onehot_groups = parse_onehot_groups(encoded_features.get(dataset))
    full_data = np.vstack((X_train, X_test))
    feature_min = np.min(full_data, axis=0)
    feature_max = np.max(full_data, axis=0)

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
    explainer, build_metrics = build_eece(
        rf,
        X_train,
        [str(column) for column in columns],
        feature_types,
    )
    if explainer is None:
        raise RuntimeError(build_metrics.get("eece_build_error") or "EECE build failed")

    unique_queries: dict[tuple[str, int], np.ndarray[Any, np.dtype[np.float64]]] = {}
    for summary_path, _summary in runs:
        _fields, rows = read_rows(summary_path.with_name("queries.csv"))
        for row in rows:
            query_text = row["query"]
            unique_queries[(query_text, int(row["target_label"]))] = np.asarray(
                json.loads(query_text), dtype=np.float64
            )
    answers: dict[tuple[str, int], dict[str, Any]] = {}
    for index, (query_key, query) in enumerate(unique_queries.items(), start=1):
        answers[query_key] = query_eece(
            explainer,
            query,
            query_key[1],
            rf,
            feature_types,
            possible_values,
            onehot_groups,
            feature_min,
            feature_max,
            l1_cost,
        )
        if index == 1 or index % 25 == 0:
            print(f"  EECE queries {index}/{len(unique_queries)}", flush=True)

    for summary_path, summary in runs:
        update_run(summary_path, summary, answers, build_metrics)
        print(f"  updated {summary.get('run_id')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add upstream EECE results to existing NPS runs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=NPS_RESULTS_DIR,
    )
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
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
            process_group(key, runs)
        except Exception as exc:
            failures += 1
            print(f"ERROR group={key}: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"{failures} EECE group(s) failed.")


if __name__ == "__main__":
    main()
