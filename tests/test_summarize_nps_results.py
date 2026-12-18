import csv
import json

import pytest

from experiments.summarize_nps_results import (
    aggregate_queries,
    build_preprocessing_query_latex_table,
    read_results,
)


def test_aggregate_queries_combines_runs_and_method_metrics() -> None:
    base = {
        "dataset": "Seeds",
        "dataset_code": "SE",
        "objective": "7",
        "certification_limit": "10000",
        "n_estimators": "200",
        "max_depth": "10",
        "cf_valid": "True",
        "lire_valid": "True",
        "certified_optimal": "True",
        "lower_bound": "1",
        "upper_bound": "1",
        "optimality_gap": "0",
        "_certified_regions": 10000,
        "_uncertified_regions": 50,
        "_rf_train_seconds": 2,
        "_ba_extraction_seconds": 3,
        "_kdtree_build_seconds": 4,
        "_lire_build_seconds": 5,
        "_eece_build_seconds": 6,
        "eece_valid": "True",
        "eece_rf_valid": "True",
        "eece_feasible": "True",
    }
    rows = [
        {
            **base,
            "_run_id": "run1",
            "seed": "1",
            "cf_distance": "1",
            "lire_distance": "2",
            "cf_distance_minus_lire": "-1",
            "cf_over_lire_ratio": "0.5",
            "cf_time_seconds": "0.1",
            "lire_time_seconds": "0.4",
            "eece_distance": "1.5",
            "eece_time_seconds": "0.2",
        },
        {
            **base,
            "_run_id": "run2",
            "seed": "2",
            "cf_distance": "3",
            "lire_distance": "2",
            "cf_distance_minus_lire": "1",
            "cf_over_lire_ratio": "1.5",
            "cf_time_seconds": "0.3",
            "lire_time_seconds": "0.8",
            "eece_distance": "2.5",
            "eece_time_seconds": "0.6",
        },
    ]

    result = aggregate_queries(rows)

    assert len(result) == 1
    summary = result[0]
    assert summary["n_runs"] == 2
    assert summary["n_queries"] == 2
    assert summary["seeds"] == "1,2"
    assert summary["mean_cf_distance"] == 2
    assert summary["mean_lire_distance"] == 2
    assert summary["mean_cf_minus_lire"] == 0
    assert summary["lire_over_cf_time_ratio"] == pytest.approx(3)
    assert summary["mean_eece_distance"] == 2
    assert summary["mean_eece_seconds"] == pytest.approx(0.4)
    assert summary["eece_valid_rate"] == 1


def test_latex_table_reports_cf_preprocessing_and_deduplicated_lire() -> None:
    runs = [
        {
            "run_id": "obj6",
            "dataset": "Seeds",
            "dataset_code": "SE",
            "objective": 6,
            "certification_limit": None,
            "n_estimators": 100,
            "max_depth": 10,
            "seed": 1,
            "ba_extraction_seconds": 2,
            "kdtree_build_seconds": 3,
            "lire_build_seconds": 1,
            "lire_build_error": None,
            "eece_build_seconds": 1.25,
            "eece_build_error": None,
        },
        {
            "run_id": "obj7",
            "dataset": "Seeds",
            "dataset_code": "SE",
            "objective": 7,
            "certification_limit": 10000,
            "n_estimators": 100,
            "max_depth": 10,
            "seed": 1,
            "ba_extraction_seconds": 4,
            "kdtree_build_seconds": 3,
            "lire_build_seconds": 1,
            "lire_build_error": None,
            "eece_build_seconds": 1.25,
            "eece_build_error": None,
        },
    ]
    common_query = {
        "dataset": "Seeds",
        "dataset_code": "SE",
        "n_estimators": "100",
        "max_depth": "10",
        "seed": "1",
        "test_index": "4",
        "target_label": "1",
        "cf_valid": "True",
        "cf_time_seconds": "0.2",
        "cf_distance": "2",
        "optimality_gap": "0.5",
        "certified_optimal": "True",
        "lire_valid": "True",
        "lire_time_seconds": "0.1",
        "lire_distance": "1.5",
        "eece_valid": "True",
        "eece_time_seconds": "0.3",
        "eece_distance": "1.25",
    }
    queries = [
        {
            **common_query,
            "_run_id": "obj6",
            "objective": "6",
            "certification_limit": "",
        },
        {
            **common_query,
            "_run_id": "obj7",
            "objective": "7",
            "certification_limit": "10000",
        },
    ]

    latex = build_preprocessing_query_latex_table(runs, queries)

    assert r"Obj.\ 6" in latex
    assert r"Obj.\ 7 ($N=10^4$)" in latex
    assert "EECE" in latex
    assert r"\label{tab:nps-obj7-budgets}" in latex
    assert r"\label{tab:nps-method-comparison}" in latex
    assert r"$T_P$ & $T_Q$ & $D$ & \%OPT & Gap" in latex
    assert "7.00 & 200.0 & 1.00 & 100.0 & 0.500" in latex
    assert "5.00 & 200.0 & 1.00" in latex
    assert "1.00 & 100.0 & 0.75" in latex
    assert "2.25 & 300.0 & 0.63" in latex
    assert r"100 trees, depth 10 ($s=1$)" in latex


def test_latex_table_uses_lire_values_when_existing_eece_result_is_invalid() -> None:
    runs = [
        {
            "run_id": "obj6",
            "dataset": "FICO",
            "dataset_code": "FI",
            "objective": 6,
            "certification_limit": None,
            "n_estimators": 100,
            "max_depth": 10,
            "seed": 1,
            "ba_extraction_seconds": 2,
            "kdtree_build_seconds": 3,
            "lire_build_seconds": 1,
            "lire_build_error": None,
            "eece_build_seconds": 4,
            "eece_build_error": None,
        }
    ]
    queries = [
        {
            "_run_id": "obj6",
            "dataset": "FICO",
            "dataset_code": "FI",
            "objective": "6",
            "certification_limit": "",
            "n_estimators": "100",
            "max_depth": "10",
            "seed": "1",
            "test_index": "1",
            "target_label": "1",
            "cf_valid": "True",
            "cf_time_seconds": "0.2",
            "cf_distance": "2",
            "eece_valid": "False",
            "eece_time_seconds": "0.3",
            "eece_distance": "inf",
            "lire_valid": "True",
            "lire_time_seconds": "0.1",
            "lire_distance": "1.5",
        }
    ]

    latex = build_preprocessing_query_latex_table(runs, queries)

    # EECE preprocessing is EECE + LiRE; query time includes both attempts.
    assert "5.00 & 400.0 & 0.75" in latex


def test_read_results_uses_latest_slurm_summary_without_losing_eece(
    tmp_path,
) -> None:
    results_dir = tmp_path / "nps"
    run_dir = results_dir / "SE_obj7_N1000000_t200_d10_s1"
    slurm_dir = results_dir / "slurm"
    run_dir.mkdir(parents=True)
    slurm_dir.mkdir()
    old_summary = {
        "status": "complete",
        "run_id": run_dir.name,
        "dataset": "Seeds",
        "dataset_code": "SE",
        "objective": 7,
        "certification_limit": 1000000,
        "n_estimators": 200,
        "max_depth": 10,
        "seed": 1,
        "ba_extraction_seconds": 160,
        "kdtree_build_seconds": 594,
        "lire_build_seconds": 5,
        "lire_build_error": None,
        "eece_build_seconds": 7,
    }
    (run_dir / "summary.json").write_text(json.dumps(old_summary))
    with (run_dir / "queries.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "dataset_code",
                "objective",
                "certification_limit",
                "n_estimators",
                "max_depth",
                "seed",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "Seeds",
                "dataset_code": "SE",
                "objective": 7,
                "certification_limit": 1000000,
                "n_estimators": 200,
                "max_depth": 10,
                "seed": 1,
            }
        )
    new_summary = {
        **old_summary,
        "ba_extraction_seconds": 3,
        "kdtree_build_seconds": 2,
        "certified_regions": 31843,
        "uncertified_regions": 0,
        "lire_build_error": "old pre-recovery LiRE failure",
    }
    (slurm_dir / "17283623_1.out").write_text("old output\n" + json.dumps(old_summary))
    (slurm_dir / "lire_17437747_1.out").write_text(
        "new output\n" + json.dumps(new_summary)
    )

    runs, _queries = read_results(results_dir)

    assert runs[0]["ba_extraction_seconds"] == 3
    assert runs[0]["kdtree_build_seconds"] == 2
    assert runs[0]["lire_build_seconds"] == 5
    assert runs[0]["lire_build_error"] is None
    assert runs[0]["eece_build_seconds"] == 7
    assert runs[0]["summary_slurm_job_id"] == 17437747


def test_latex_distance_is_ratio_of_matched_query_sums() -> None:
    run = dict(run_id="obj6", dataset="Seeds", dataset_code="SE",
               objective=6, n_estimators=100, max_depth=10, seed=1)
    queries = []
    for seed, test_index, optimal, candidate in [(1, 0, 2, 3), (1, 1, 8, 9), (2, 0, 4, 5)]:
        common = dict(run, seed=seed, test_index=test_index, target_label=1,
                      cf_valid=True, cf_time_seconds=0.2)
        queries.extend([
            dict(common, objective=7, certification_limit=10000, cf_distance=candidate),
            dict(common, objective=6, cf_distance=optimal),
        ])
    latex = build_preprocessing_query_latex_table([run], queries)
    # (3 + 9 + 5) / (2 + 8 + 4) = 1.21428..., rounded upward.
    assert "-- & 200.0 & 1.22" in latex
    assert "-- & 200.0 & 1.00" in latex


def test_query_time_millisecond_formatting() -> None:
    from experiments.summarize_nps_results import format_query_milliseconds

    for milliseconds, expected in [
        (1.2, "1.20"), (12, "12.0"), (3.4, "3.40"), (0.23, "0.23"),
        (123.4, "123.4"), (12903.1, "12903.1"),
    ]:
        assert format_query_milliseconds(milliseconds / 1000) == expected
    assert format_query_milliseconds(None) == "--"
