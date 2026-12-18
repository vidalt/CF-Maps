from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from experiments.parameters import NPS_RESULTS_DIR

RUN_COLUMNS = [
    "run_id",
    "status",
    "schema_version",
    "dataset",
    "dataset_code",
    "objective",
    "certification_limit",
    "norm",
    "n_estimators",
    "max_depth",
    "seed",
    "test_queries",
    "valid_counterfactuals",
    "certified_optimal_queries",
    "certified_regions",
    "uncertified_regions",
    "rf_train_seconds",
    "ba_extraction_seconds",
    "kdtree_build_seconds",
    "lire_build_seconds",
    "lire_build_error",
    "lire_regions",
    "lire_valid_counterfactuals",
    "mean_cf_seconds",
    "median_cf_seconds",
    "mean_lire_seconds",
    "median_lire_seconds",
    "mean_lire_distance",
    "mean_optimality_gap",
    "mean_cf_distance_minus_lire",
    "eece_build_seconds",
    "eece_build_error",
    "eece_upstream_commit",
    "eece_source",
    "eece_internal_distance",
    "eece_reported_distance",
    "eece_resume_status",
    "eece_valid_counterfactuals",
    "eece_rf_valid_counterfactuals",
    "eece_feasible_counterfactuals",
    "mean_eece_seconds",
    "median_eece_seconds",
    "mean_eece_distance",
    "total_seconds",
    "summary_path",
    "query_log_path",
    "summary_source",
    "summary_slurm_job_id",
]

AGGREGATE_COLUMNS = [
    "dataset",
    "dataset_code",
    "objective",
    "certification_limit",
    "n_estimators",
    "max_depth",
    "n_runs",
    "seeds",
    "n_queries",
    "cf_valid_rate",
    "lire_valid_rate",
    "certified_optimal_rate",
    "mean_cf_distance",
    "median_cf_distance",
    "mean_lire_distance",
    "median_lire_distance",
    "mean_cf_minus_lire",
    "mean_cf_over_lire_ratio",
    "mean_cf_seconds",
    "median_cf_seconds",
    "mean_lire_seconds",
    "median_lire_seconds",
    "lire_over_cf_time_ratio",
    "eece_valid_rate",
    "eece_rf_valid_rate",
    "eece_feasible_rate",
    "mean_eece_distance",
    "median_eece_distance",
    "mean_eece_seconds",
    "median_eece_seconds",
    "mean_lower_bound",
    "mean_upper_bound",
    "mean_optimality_gap",
    "mean_certified_regions",
    "mean_uncertified_regions",
    "mean_rf_train_seconds",
    "mean_ba_extraction_seconds",
    "mean_kdtree_build_seconds",
    "mean_lire_build_seconds",
    "mean_eece_build_seconds",
]

NPS_RERUN_FIELDS = {
    "status",
    "schema_version",
    "run_id",
    "dataset",
    "dataset_code",
    "objective",
    "certification_limit",
    "norm",
    "n_estimators",
    "max_depth",
    "seed",
    "test_queries",
    "valid_counterfactuals",
    "certified_optimal_queries",
    "certified_regions",
    "uncertified_regions",
    "rf_train_seconds",
    "ba_extraction_seconds",
    "kdtree_build_seconds",
    "mean_cf_seconds",
    "median_cf_seconds",
    "mean_optimality_gap",
    "total_seconds",
    "tree_path",
    "extraction_log_path",
    "query_log_path",
    "host",
    "python",
}


def finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def true_value(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def median(values: Iterable[float]) -> float | None:
    items = sorted(values)
    if not items:
        return None
    middle = len(items) // 2
    if len(items) % 2:
        return items[middle]
    return 0.5 * (items[middle - 1] + items[middle])


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: row.get(column, "") for column in columns} for row in rows
        )


def latest_slurm_summaries(
    results_dir: Path,
) -> dict[str, tuple[int, Path, dict[str, Any]]]:
    """Return the newest complete NPS summary logged for each run.

    Slurm job IDs are monotonically increasing. Some recovery jobs reran NPS
    experiments but left an older summary.json beside a newer queries.csv.
    Reading the latest logged JSON restores a consistent run without rewriting
    the archived experimental files.
    """
    latest: dict[str, tuple[int, Path, dict[str, Any]]] = {}
    decoder = json.JSONDecoder()
    for log_path in sorted((results_dir / "slurm").glob("*.out")):
        match = re.search(r"(?:^|_)(\d+)_(\d+)\.out$", log_path.name)
        if match is None:
            continue
        job_id = int(match.group(1))
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        position = 0
        while (position := text.find("{", position)) >= 0:
            try:
                candidate, end = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                position += 1
                continue
            position = end
            if (
                not isinstance(candidate, dict)
                or candidate.get("status") != "complete"
                or not candidate.get("run_id")
            ):
                continue
            run_id = str(candidate["run_id"])
            previous = latest.get(run_id)
            if previous is None or job_id > previous[0]:
                latest[run_id] = (job_id, log_path, candidate)
    return latest


def read_results(
    results_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    logged_summaries = latest_slurm_summaries(results_dir)
    for summary_path in sorted(results_dir.glob("*/summary.json")):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"WARNING: cannot read {summary_path}: {exc}")
            continue
        run_id = str(summary.get("run_id", ""))
        logged = logged_summaries.get(run_id)
        if logged is not None:
            job_id, log_path, logged_summary = logged
            # Keep fields appended or repaired by later LiRE/EECE recovery.
            # Only replace the CFMaps fields produced by the NPS rerun.
            summary.update(
                {
                    field: logged_summary[field]
                    for field in NPS_RERUN_FIELDS
                    if field in logged_summary
                }
            )
            summary["summary_source"] = str(log_path)
            summary["summary_slurm_job_id"] = job_id
        else:
            summary["summary_source"] = str(summary_path)
            summary["summary_slurm_job_id"] = ""
        summary["summary_path"] = str(summary_path)
        query_path = Path(
            summary.get("query_log_path") or summary_path.with_name("queries.csv")
        )
        if summary_path.with_name("queries.csv").exists():
            # Result directories are often copied from the cluster, making the
            # absolute path recorded on the compute node stale.
            query_path = summary_path.with_name("queries.csv")
        summary["query_log_path"] = str(query_path)
        runs.append(summary)
        if not query_path.exists():
            print(
                f"WARNING: missing query log for {summary.get('run_id')}: {query_path}"
            )
            continue
        with query_path.open("r", encoding="utf-8", newline="") as handle:
            for query in csv.DictReader(handle):
                query["_run_id"] = summary.get("run_id")
                query["_certified_regions"] = summary.get("certified_regions")
                query["_uncertified_regions"] = summary.get("uncertified_regions")
                query["_rf_train_seconds"] = summary.get("rf_train_seconds")
                query["_ba_extraction_seconds"] = summary.get("ba_extraction_seconds")
                query["_kdtree_build_seconds"] = summary.get("kdtree_build_seconds")
                query["_lire_build_seconds"] = summary.get("lire_build_seconds")
                query["_eece_build_seconds"] = summary.get("eece_build_seconds")
                queries.append(query)
    return runs, queries


def aggregate_queries(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in queries:
        key = (
            row.get("dataset"),
            row.get("dataset_code"),
            row.get("objective"),
            row.get("certification_limit") or "",
            row.get("n_estimators"),
            row.get("max_depth"),
        )
        groups[key].append(row)

    output: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        run_ids = {row.get("_run_id") for row in rows}
        seeds = sorted({int(row["seed"]) for row in rows if row.get("seed")})

        def numbers(column: str) -> list[float]:
            return [
                number
                for row in rows
                if (number := finite_float(row.get(column))) is not None
            ]

        def run_numbers(column: str) -> list[float]:
            by_run: dict[Any, float] = {}
            for row in rows:
                number = finite_float(row.get(column))
                if number is not None:
                    by_run[row.get("_run_id")] = number
            return list(by_run.values())

        def boolean_rate(column: str) -> float | None:
            available = [row for row in rows if str(row.get(column, "")).strip() != ""]
            return mean(float(true_value(row.get(column))) for row in available)

        cf_distances = numbers("cf_distance")
        lire_distances = [
            float(row["lire_distance"])
            for row in rows
            if true_value(row.get("lire_valid"))
            and finite_float(row.get("lire_distance")) is not None
        ]
        cf_times = numbers("cf_time_seconds")
        lire_times = [
            float(row["lire_time_seconds"])
            for row in rows
            if true_value(row.get("lire_valid"))
            and finite_float(row.get("lire_time_seconds")) is not None
        ]
        eece_distances = [
            float(row["eece_distance"])
            for row in rows
            if true_value(row.get("eece_valid"))
            and finite_float(row.get("eece_distance")) is not None
        ]
        eece_times = numbers("eece_time_seconds")
        output.append(
            {
                "dataset": key[0],
                "dataset_code": key[1],
                "objective": key[2],
                "certification_limit": key[3],
                "n_estimators": key[4],
                "max_depth": key[5],
                "n_runs": len(run_ids),
                "seeds": ",".join(map(str, seeds)),
                "n_queries": len(rows),
                "cf_valid_rate": mean(
                    float(true_value(r.get("cf_valid"))) for r in rows
                ),
                "lire_valid_rate": mean(
                    float(true_value(r.get("lire_valid"))) for r in rows
                ),
                "eece_valid_rate": boolean_rate("eece_valid"),
                "eece_rf_valid_rate": boolean_rate("eece_rf_valid"),
                "eece_feasible_rate": boolean_rate("eece_feasible"),
                "certified_optimal_rate": mean(
                    float(true_value(r.get("certified_optimal"))) for r in rows
                ),
                "mean_cf_distance": mean(cf_distances),
                "median_cf_distance": median(cf_distances),
                "mean_lire_distance": mean(lire_distances),
                "median_lire_distance": median(lire_distances),
                "mean_eece_distance": mean(eece_distances),
                "median_eece_distance": median(eece_distances),
                "mean_cf_minus_lire": mean(numbers("cf_distance_minus_lire")),
                "mean_cf_over_lire_ratio": mean(numbers("cf_over_lire_ratio")),
                "mean_cf_seconds": mean(cf_times),
                "median_cf_seconds": median(cf_times),
                "mean_lire_seconds": mean(lire_times),
                "median_lire_seconds": median(lire_times),
                "mean_eece_seconds": mean(eece_times),
                "median_eece_seconds": median(eece_times),
                "lire_over_cf_time_ratio": (
                    mean(lire_times) / mean(cf_times)
                    if mean(lire_times) is not None
                    and mean(cf_times) is not None
                    and mean(cf_times) > 0
                    else None
                ),
                "mean_lower_bound": mean(numbers("lower_bound")),
                "mean_upper_bound": mean(numbers("upper_bound")),
                "mean_optimality_gap": mean(numbers("optimality_gap")),
                "mean_certified_regions": mean(run_numbers("_certified_regions")),
                "mean_uncertified_regions": mean(run_numbers("_uncertified_regions")),
                "mean_rf_train_seconds": mean(run_numbers("_rf_train_seconds")),
                "mean_ba_extraction_seconds": mean(
                    run_numbers("_ba_extraction_seconds")
                ),
                "mean_kdtree_build_seconds": mean(run_numbers("_kdtree_build_seconds")),
                "mean_lire_build_seconds": mean(run_numbers("_lire_build_seconds")),
                "mean_eece_build_seconds": mean(run_numbers("_eece_build_seconds")),
            }
        )
    return output


def method_key(objective: Any, certification_limit: Any) -> str | None:
    try:
        objective_int = int(objective)
    except (TypeError, ValueError):
        return None
    if objective_int == 6:
        return "obj6"
    if objective_int == 7:
        try:
            return f"obj7_{int(certification_limit)}"
        except (TypeError, ValueError):
            return None
    return None


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def format_metric(value: float | None, digits: int) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def format_query_milliseconds(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    milliseconds = seconds * 1000
    digits = 2 if round(milliseconds, 2) < 10 else 1
    return f"{milliseconds:.{digits}f}"


def build_preprocessing_query_latex_table(
    runs: list[dict[str, Any]],
    queries: list[dict[str, Any]],
) -> str:
    """Build the seed-averaged CFMaps/LiRE/EECE reviewer tables.

    CFMaps preprocessing is BA extraction plus KD-tree construction. LiRE
    preprocessing is its construction time. EECE preprocessing includes EECE
    and LiRE construction because invalid EECE results use the LiRE fallback.
    RF training is intentionally excluded from all methods.
    """
    config_type = tuple[str, str, int, int]
    run_by_id = {str(run.get("run_id")): run for run in runs}
    configs: set[config_type] = set()
    seeds_by_config: dict[config_type, set[int]] = defaultdict(set)
    preprocessing: dict[tuple[config_type, str], list[float]] = defaultdict(list)
    query_times: dict[tuple[config_type, str], list[float]] = defaultdict(list)
    distances: dict[tuple[config_type, str], list[tuple[float, float]]] = defaultdict(list)
    gaps: dict[tuple[config_type, str], list[float]] = defaultdict(list)
    optimal_flags: dict[tuple[config_type, str], list[float]] = defaultdict(list)

    # Run-level preprocessing values are averaged once per seed/run.
    lire_preprocessing_seen: set[tuple[config_type, int]] = set()
    eece_preprocessing_seen: set[tuple[config_type, int]] = set()
    for run in runs:
        try:
            config = (
                str(run["dataset"]),
                str(run["dataset_code"]),
                int(run["n_estimators"]),
                int(run["max_depth"]),
            )
            seed = int(run["seed"])
        except (KeyError, TypeError, ValueError):
            continue
        configs.add(config)
        seeds_by_config[config].add(seed)
        selected_method = method_key(
            run.get("objective"), run.get("certification_limit")
        )
        ba_time = finite_float(run.get("ba_extraction_seconds"))
        kd_time = finite_float(run.get("kdtree_build_seconds"))
        if selected_method is not None and ba_time is not None and kd_time is not None:
            preprocessing[(config, selected_method)].append(ba_time + kd_time)

        lire_time = finite_float(run.get("lire_build_seconds"))
        lire_identity = (config, seed)
        if (
            lire_time is not None
            and not run.get("lire_build_error")
            and lire_identity not in lire_preprocessing_seen
        ):
            preprocessing[(config, "lire")].append(lire_time)
            lire_preprocessing_seen.add(lire_identity)

        eece_time = finite_float(run.get("eece_build_seconds"))
        eece_identity = (config, seed)
        if (
            eece_time is not None
            and lire_time is not None
            and not run.get("eece_build_error")
            and not run.get("lire_build_error")
            and eece_identity not in eece_preprocessing_seen
        ):
            # The invalid-result fallback uses the separately constructed LiRE
            # explainer, so both construction costs belong to the EECE pipeline.
            preprocessing[(config, "eece")].append(eece_time + lire_time)
            eece_preprocessing_seen.add(eece_identity)

    def query_identity(row: dict[str, Any]) -> tuple[Any, ...]:
        test_index = row.get("test_index")
        if test_index in (None, ""):
            test_index = row.get("query_index")
        return (
            str(row.get("dataset")), str(row.get("dataset_code")),
            int(row["n_estimators"]), int(row["max_depth"]),
            int(row["seed"]), str(test_index), str(row.get("target_label")),
        )

    optimal_distances = {}
    for row in queries:
        if method_key(row.get("objective"), row.get("certification_limit")) != "obj6":
            continue
        distance = finite_float(row.get("cf_distance"))
        if distance is not None and true_value(row.get("cf_valid")):
            optimal_distances[query_identity(row)] = distance

    def add_distance(method: str, distance: float) -> None:
        optimal_distance = optimal_distances.get(query_identity(row))
        if optimal_distance is not None:
            distances[(config, method)].append((distance, optimal_distance))

    def format_distance_ratio(key: tuple[config_type, str]) -> str:
        values = distances.get(key, [])
        if not values:
            return "--"
        optimal_sum = math.fsum(optimal for _, optimal in values)
        if math.isclose(optimal_sum, 0.0, abs_tol=1e-12):
            return "--"
        ratio = math.fsum(distance for distance, _ in values) / optimal_sum
        return f"{math.ceil(ratio * 100) / 100:.2f}"

    # Query-level values are pooled across seeds. LiRE and EECE rows are
    # deduplicated because the same RF/query appears in all extraction runs.
    lire_query_seen: set[tuple[config_type, int, str, str]] = set()
    eece_query_seen: set[tuple[config_type, int, str, str]] = set()
    for row in queries:
        run = run_by_id.get(str(row.get("_run_id")), {})
        try:
            config = (
                str(row["dataset"]),
                str(row["dataset_code"]),
                int(row["n_estimators"]),
                int(row["max_depth"]),
            )
            seed = int(row["seed"])
        except (KeyError, TypeError, ValueError):
            continue
        selected_method = method_key(
            row.get("objective"), row.get("certification_limit")
        )
        if selected_method is not None:
            query_time = finite_float(row.get("cf_time_seconds"))
            distance = finite_float(row.get("cf_distance"))
            gap = finite_float(row.get("optimality_gap"))
            if query_time is not None:
                query_times[(config, selected_method)].append(query_time)
            if distance is not None and true_value(row.get("cf_valid")):
                add_distance(selected_method, distance)
            cf_valid = true_value(row.get("cf_valid"))
            if gap is not None and cf_valid:
                gaps[(config, selected_method)].append(gap)
            if selected_method.startswith("obj7_"):
                optimal_flags[(config, selected_method)].append(
                    float(cf_valid and true_value(row.get("certified_optimal")))
                )

        shared_identity = (
            config,
            seed,
            str(row.get("test_index") or row.get("query_index")),
            str(row.get("target_label")),
        )
        if shared_identity not in lire_query_seen:
            lire_query_seen.add(shared_identity)
            lire_time = finite_float(row.get("lire_time_seconds"))
            lire_distance = finite_float(row.get("lire_distance"))
            if lire_time is not None:
                query_times[(config, "lire")].append(lire_time)
            if lire_distance is not None and true_value(row.get("lire_valid")):
                add_distance("lire", lire_distance)

        if shared_identity not in eece_query_seen:
            eece_query_seen.add(shared_identity)
            eece_time = finite_float(row.get("eece_time_seconds"))
            eece_distance = finite_float(row.get("eece_distance"))
            if eece_time is not None and true_value(row.get("eece_valid")):
                query_times[(config, "eece")].append(eece_time)
                if eece_distance is not None:
                    add_distance("eece", eece_distance)
            elif eece_time is not None and true_value(row.get("lire_valid")):
                # Table-only fallback: use the already-recorded LiRE result;
                # neither queries.csv nor summary.json is modified.
                lire_time = finite_float(row.get("lire_time_seconds"))
                lire_distance = finite_float(row.get("lire_distance"))
                if lire_time is not None:
                    query_times[(config, "eece")].append(eece_time + lire_time)
                if lire_distance is not None:
                    add_distance("eece", lire_distance)

    sorted_configs = sorted(configs, key=lambda c: (c[0], c[2], c[3]))

    def configuration_cells(config: config_type) -> tuple[str, str]:
        dataset, _dataset_code, trees, depth = config
        seed_count = len(seeds_by_config[config])
        configuration = f"{trees} trees, depth {depth}" + (
            f" ($s={seed_count}$)" if seed_count != 5 else ""
        )
        return latex_escape(dataset), configuration

    def add_dataset_rows(lines: list[str], row_builder: Any, final_column: int) -> None:
        previous_dataset: str | None = None
        for index, config in enumerate(sorted_configs):
            dataset, configuration = configuration_cells(config)
            dataset_cell = dataset if dataset != previous_dataset else ""
            previous_dataset = dataset
            lines.append(
                f"{dataset_cell} & {configuration} & "
                + " & ".join(row_builder(config))
                + r" \\"
            )
            if (
                index + 1 < len(sorted_configs)
                and sorted_configs[index + 1][0] != config[0]
            ):
                lines.append(r"\midrule")
            elif index + 1 < len(sorted_configs):
                lines.append(rf"\cline{{2-{final_column}}}")

    obj7_methods = [
        ("obj7_10000", r"$N=10^4$"),
        ("obj7_100000", r"$N=10^5$"),
        ("obj7_1000000", r"$N=10^6$"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll" + "ccccc" * 3 + "}",
        r"\toprule",
        (
            r"Dataset & Forest configuration & "
            + " & ".join(
                rf"\multicolumn{{5}}{{c}}{{Obj.\ 7 ({label})}}"
                for _method, label in obj7_methods
            )
            + r" \\"
        ),
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}\cmidrule(lr){13-17}",
        (
            r" &  & "
            + " & ".join([r"$T_P$", r"$T_Q$", r"$D$", r"\%OPT", r"Gap"] * 3)
            + r" \\"
        ),
        r"\midrule",
    ]

    def obj7_row(config: config_type) -> list[str]:
        cells: list[str] = []
        for selected_method, _label in obj7_methods:
            key = (config, selected_method)
            opt_rate = mean(optimal_flags.get(key, []))
            cells.extend(
                [
                    format_metric(mean(preprocessing.get(key, [])), 2),
                    format_query_milliseconds(mean(query_times.get(key, []))),
                    format_distance_ratio(key),
                    (
                        format_metric(100.0 * opt_rate, 1)
                        if opt_rate is not None
                        else "--"
                    ),
                    format_metric(mean(gaps.get(key, [])), 3),
                ]
            )
        return cells

    add_dataset_rows(lines, obj7_row, 17)
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            (
                r"\caption{Comparison of the three Obj.\ 7 certification budgets. "
                r"$T_P$ is preprocessing time (BA extraction plus KD-tree "
                r"construction), $T_Q$ is mean query time, $D$ is the ratio of summed "
                r"$\ell_1$ distances to those of CFMaps (Obj.\ 6) on the same valid "
                r"queries, rounded up to two "
                r"decimal places, \%OPT is the percentage of queries certified optimal "
                r"($U\leq L$ up to numerical tolerance), and Gap is the mean "
                r"optimality gap $U-L$. $T_P$ is in seconds and $T_Q$ is in milliseconds. Values are averaged "
                r"over five seeds unless a different seed count $s$ is shown.}"
            ),
            r"\label{tab:nps-obj7-budgets}",
            r"\end{table*}",
            "",
        ]
    )

    comparison_methods = [
        ("obj6", r"Obj.\ 6"),
        ("obj7_1000000", r"Obj.\ 7 ($N=10^6$)"),
        ("lire", "LiRE"),
        ("eece", "EECE"),
    ]
    lines.extend(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{ll" + "ccc" * 4 + "}",
            r"\toprule",
            (
                r"Dataset & Forest configuration & "
                + " & ".join(
                    rf"\multicolumn{{3}}{{c}}{{{label}}}"
                    for _method, label in comparison_methods
                )
                + r" \\"
            ),
            (
                r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}"
                r"\cmidrule(lr){9-11}\cmidrule(lr){12-14}"
            ),
            (r" &  & " + " & ".join([r"$T_P$", r"$T_Q$", r"$D$"] * 4) + r" \\"),
            r"\midrule",
        ]
    )

    def comparison_row(config: config_type) -> list[str]:
        cells: list[str] = []
        for selected_method, _label in comparison_methods:
            key = (config, selected_method)
            cells.extend(
                [
                    format_metric(mean(preprocessing.get(key, [])), 2),
                    format_query_milliseconds(mean(query_times.get(key, []))),
                    format_distance_ratio(key),
                ]
            )
        return cells

    add_dataset_rows(lines, comparison_row, 14)
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            (
                r"\caption{Comparison of Obj.\ 6, Obj.\ 7 with $N=10^6$, "
                r"LiRE, and EECE. $T_P$ is preprocessing time, $T_Q$ is mean query "
                r"time, and $D$ is the ratio of summed $\ell_1$ distances to those of "
                r"CFMaps (Obj.\ 6) on the same valid queries, rounded up to two "
                r"decimal places. CFMaps preprocessing "
                r"includes BA extraction and KD-tree construction; LiRE "
                r"preprocessing is its explainer construction time; EECE "
                r"preprocessing includes both EECE and LiRE construction. Distance "
                r"sums include only valid, domain-feasible counterfactuals "
                r"with a valid Obj.\ 6 reference distance. "
                r"When EECE returns an invalid counterfactual, its result is the "
                r"valid LiRE counterfactual for the same query and its query time "
                r"includes both attempts. "
                r"RF training is excluded. "
                r"$T_P$ is in seconds and $T_Q$ is in milliseconds. Values are averaged over five seeds unless "
                r"a different seed count $s$ is shown.}"
            ),
            r"\label{tab:nps-method-comparison}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize CFMaps NPS experiments.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=NPS_RESULTS_DIR,
        help=(
            "Directory containing NPS run folders. Defaults to "
            "experiments/results/nps/."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to RESULTS_DIR/summary.",
    )
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    output_dir = (
        args.output_dir.resolve() if args.output_dir else results_dir / "summary"
    )
    runs, queries = read_results(results_dir)
    aggregates = aggregate_queries(queries)
    write_csv(output_dir / "runs.csv", RUN_COLUMNS, runs)
    write_csv(output_dir / "aggregate.csv", AGGREGATE_COLUMNS, aggregates)
    latex_path = output_dir / "preprocessing_query_distance_gap.tex"
    latex_path.write_text(
        build_preprocessing_query_latex_table(runs, queries),
        encoding="utf-8",
    )
    print(
        f"Read {len(runs)} completed runs and {len(queries)} query rows.\n"
        f"Wrote {output_dir / 'runs.csv'}\n"
        f"Wrote {output_dir / 'aggregate.csv'}\n"
        f"Wrote {latex_path}"
    )


if __name__ == "__main__":
    main()
