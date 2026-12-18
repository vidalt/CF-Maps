from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.plot_figures import (
    _build_time_mu_sd,
    _fmt_table_value,
    _paired_error_values_vs_mip,
    _table_distance_ratio_vs_optimal,
    build_raw_result_frames,
    cumulative_time_mu_min_max_for_method,
    cumulative_time_mu_sd_for_method,
    make_table1_latex,
    total_time_k_values_for_method,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_table1_eece_preprocessing_always_includes_lire_once() -> None:
    configs = pd.DataFrame(
        [
            {"eece_build_time": 2.0, "lire_build_time": 3.0},
            {
                "eece_build_time": 7.0,
                "eece_raw_build_time": 3.0,
                "lire_build_time": 4.0,
            },
            {"lire_build_time": 100.0},  # No EECE measurement: do not invent one.
        ]
    )
    mean, std = _build_time_mu_sd(configs, "eece")
    assert mean == 6.0
    assert np.isclose(std, np.std([5.0, 7.0], ddof=1))


def test_plot_figures_reads_raw_json_without_aggregating_costs(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    for seed, dice_cost in [(1, 3.0), (2, 10.0)]:
        _write_json(
            results_dir
            / f"performances_{dataset}_estimators100_depth5_seed{seed}.json",
            [
                {
                    "rf_train_accuracy": 1.0,
                    "rf_test_accuracy": 0.9,
                    "selected_methods": [
                        "mip",
                        "cfmaps",
                        "ftweak",
                        "dice",
                        "lore",
                    ],
                    "mip_build_time": 1.0,
                    "cfmaps_build_time": 2.0,
                    "dice_build_time": 3.0,
                    "lore_build_time": 4.0,
                },
                {
                    "query": [0.0, 1.0],
                    "mip_cost": 1.0,
                    "mip_explain_time": 0.1,
                    "mip_valid": True,
                    "cfmaps_cost": 1.0,
                    "cfmaps_explain_time": 0.2,
                    "cfmaps_valid": True,
                    "ftweak_cost": 2.0,
                    "ftweak_explain_time": 0.3,
                    "ftweak_valid": False,
                    "dice_cost": dice_cost,
                    "dice_explain_time": 0.4,
                    "dice_valid": True,
                    "lore_cost": 2.5,
                    "lore_explain_time": 0.5,
                    "lore_valid": True,
                    "lore_local_valid": seed == 1,
                    "lore_rule_count": 7 + seed,
                },
            ],
        )

    df_cfg, df_points = build_raw_result_frames(results_dir)

    assert len(df_cfg) == 2
    assert len(df_points) == 2
    np.testing.assert_allclose(
        sorted(df_points["dice_cost"].astype(float).tolist()), [3.0, 10.0]
    )
    np.testing.assert_allclose(
        sorted(total_time_k_values_for_method(df_cfg, df_points, "dice", k=1)),
        [3.4, 3.4],
    )

    table = make_table1_latex(df_cfg, df_points, n_estimators=100, max_depth=5)
    assert "DiCE" in table
    assert "BC" in table
    assert "$D$" in table
    assert r"$T_{50}$" not in table
    assert r"$T_0$" not in table
    assert r"$T_P$" in table
    assert table.count(r"\%F") == 6
    assert "EECE" in table


def test_fmt_table_value_uses_plain_decimal_notation() -> None:
    assert _fmt_table_value(999.9) == "999.9"
    assert _fmt_table_value(12_500_000.0) == "12500000.0"


def test_plot_figures_requires_actual_valid_mip_counterfactual(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed1.json",
        [
            {
                "selected_methods": ["mip", "dice"],
                "mip_build_time": 1.0,
                "dice_build_time": 2.0,
            },
            {
                "query": [0.0, 1.0],
                "mip_cost": 1.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": None,
                "dice_cost": 2.0,
                "dice_explain_time": 0.2,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
            },
        ],
    )
    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed2.json",
        [
            {
                "selected_methods": ["mip", "dice"],
                "mip_build_time": 1.0,
                "dice_build_time": 2.0,
            },
            {
                "query": [0.0, 1.0],
                "mip_cost": 1.5,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [1.0, 0.0],
                "dice_cost": 3.0,
                "dice_explain_time": 0.2,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
            },
        ],
    )

    df_cfg, df_points = build_raw_result_frames(results_dir)

    assert _paired_error_values_vs_mip(df_points, "mip", valid_only=True) == [0.0]
    assert _paired_error_values_vs_mip(df_points, "dice", valid_only=True) == [1.5]

    assert _table_distance_ratio_vs_optimal(df_points, "dice") == 2.0


def test_table_distance_ratio_prefers_explicit_optimal_cost_column() -> None:
    df_points = pd.DataFrame(
        [
            {
                "dice_cost": 6.0,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
                "cf_optimal_cost": 3.0,
            },
            {
                "dice_cost": 10.0,
                "dice_valid": False,
                "dice_cf": None,
                "cf_optimal_cost": 2.0,
            },
        ]
    )

    assert _table_distance_ratio_vs_optimal(df_points, "dice") == 2.0


def test_table_distance_ratio_falls_back_to_cfmaps_when_mip_is_missing() -> None:
    df_points = pd.DataFrame(
        [
            {
                "cfmaps_cost": 4.0,
                "cfmaps_valid": True,
                "cfmaps_cf": [1.0, 0.0],
                "dice_cost": 7.0,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
            },
            {
                "cfmaps_cost": 2.0,
                "cfmaps_valid": True,
                "cfmaps_cf": [0.0, 1.0],
                "dice_cost": 5.0,
                "dice_valid": True,
                "dice_cf": [0.0, 1.0],
            },
        ]
    )

    assert _table_distance_ratio_vs_optimal(df_points, "dice") == 2.0


def test_table1_uses_distance_ratio_for_valid_counterfactuals(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed1.json",
        [
            {
                "selected_methods": ["mip", "dice"],
                "mip_build_time": 10.0,
                "dice_build_time": 20.0,
            },
            {
                "query": [0.0, 1.0],
                "mip_cost": 4.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [1.0, 0.0],
                "dice_cost": 7.0,
                "dice_explain_time": 0.2,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
            },
            {
                "query": [1.0, 0.0],
                "mip_cost": 2.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [0.0, 1.0],
                "dice_cost": 3.0,
                "dice_explain_time": 0.2,
                "dice_valid": True,
                "dice_cf": [0.0, 1.0],
            },
        ],
    )

    df_cfg, df_points = build_raw_result_frames(results_dir)

    table = make_table1_latex(
        df_cfg,
        df_points,
        n_estimators=100,
        max_depth=5,
        methods=("mip", "dice"),
    )

    assert "BC & 10.0 & 0.2 & 0.0 & 1.0 & 0.4 & 0.0 & 1.7" in table
    assert r" & $T_P$ & $T_{1000}$ & \%F & $D$ & $T_{1000}$ & \%F & $D$ \\" in table
    assert r"\multicolumn{4}{c}{OCEAN}" in table
    assert r"\multicolumn{3}{c}{DiCE}" in table


def test_table1_keeps_legacy_error_metric_argument_for_compatibility(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed1.json",
        [
            {
                "selected_methods": ["mip", "dice"],
                "mip_build_time": 10.0,
                "dice_build_time": 20.0,
            },
            {
                "query": [0.0, 1.0],
                "mip_cost": 4.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [1.0, 0.0],
                "dice_cost": 7.0,
                "dice_explain_time": 0.2,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
            },
            {
                "query": [1.0, 0.0],
                "mip_cost": 2.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [0.0, 1.0],
                "dice_cost": 3.0,
                "dice_explain_time": 0.2,
                "dice_valid": True,
                "dice_cf": [0.0, 1.0],
            },
        ],
    )

    df_cfg, df_points = build_raw_result_frames(results_dir)

    table = make_table1_latex(
        df_cfg,
        df_points,
        n_estimators=100,
        max_depth=5,
        methods=("mip", "dice"),
        error_metric="overall_error_pct",
    )

    assert "BC & 10.0 & 0.2 & 0.0 & 1.0 & 0.4 & 0.0 & 1.7" in table


def test_paired_error_treats_nearly_equal_costs_as_equal(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed1.json",
        [
            {
                "selected_methods": ["mip", "cfmaps"],
                "mip_build_time": 1.0,
                "cfmaps_build_time": 2.0,
            },
            {
                "query": [0.0, 1.0],
                "mip_cost": 1.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [1.0, 0.0],
                "cfmaps_cost": 1.00005,
                "cfmaps_explain_time": 0.2,
                "cfmaps_valid": True,
                "cfmaps_cf": [1.0, 0.0],
            },
        ],
    )

    _, df_points = build_raw_result_frames(results_dir)

    assert _paired_error_values_vs_mip(df_points, "cfmaps", valid_only=True) == [0.0]


def test_build_raw_result_frames_adds_extraction_time_to_cfmaps_build_time(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed1.json",
        [
            {
                "selected_methods": ["cfmaps"],
                "cfmaps_build_time": 2.0,
            },
            {
                "query": [0.0, 1.0],
                "cfmaps_cost": 1.0,
                "cfmaps_explain_time": 0.2,
                "cfmaps_valid": True,
                "cfmaps_cf": [1.0, 0.0],
            },
        ],
    )
    _write_json(
        results_dir / f"experiment_{dataset}_estimators100_depth5_seed1.json",
        {"extraction_time": 1.5},
    )

    df_cfg, _ = build_raw_result_frames(results_dir)

    assert len(df_cfg) == 1
    assert float(df_cfg.iloc[0]["cfmaps_build_time"]) == 3.5


def test_cumulative_time_can_shuffle_query_order_for_numcf_plot() -> None:
    sub_cfg = pd.DataFrame(
        [{"dataset": "BC", "n_estimators": 100, "max_depth": 5, "seed": 1}]
    )
    sub_pts = pd.DataFrame(
        [
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 1,
                "point_idx": 0,
                "cfmaps_explain_time": 1.0,
            },
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 1,
                "point_idx": 1,
                "cfmaps_explain_time": 2.0,
            },
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 1,
                "point_idx": 2,
                "cfmaps_explain_time": 3.0,
            },
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 1,
                "point_idx": 3,
                "cfmaps_explain_time": 4.0,
            },
        ]
    )

    x, mu, sd = cumulative_time_mu_sd_for_method(
        sub_cfg,
        sub_pts,
        "cfmaps",
        include_build_time=False,
        shuffle_seed=42,
    )

    np.testing.assert_array_equal(x, np.asarray([0, 1, 2, 3, 4], dtype=np.int64))
    np.testing.assert_allclose(mu, [0.0, 4.0, 7.0, 9.0, 10.0])
    np.testing.assert_allclose(sd, np.zeros(5))


def test_cumulative_time_can_compute_min_max_envelope_for_numcf_plot() -> None:
    sub_cfg = pd.DataFrame(
        [
            {"dataset": "BC", "n_estimators": 100, "max_depth": 5, "seed": 1},
            {"dataset": "BC", "n_estimators": 100, "max_depth": 5, "seed": 2},
        ]
    )
    sub_pts = pd.DataFrame(
        [
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 1,
                "point_idx": 0,
                "cfmaps_explain_time": 1.0,
            },
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 1,
                "point_idx": 1,
                "cfmaps_explain_time": 2.0,
            },
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 2,
                "point_idx": 0,
                "cfmaps_explain_time": 3.0,
            },
            {
                "dataset": "BC",
                "n_estimators": 100,
                "max_depth": 5,
                "seed": 2,
                "point_idx": 1,
                "cfmaps_explain_time": 4.0,
            },
        ]
    )

    x, mu, min_curve, max_curve = cumulative_time_mu_min_max_for_method(
        sub_cfg,
        sub_pts,
        "cfmaps",
        include_build_time=False,
    )

    np.testing.assert_array_equal(x, np.asarray([0, 1, 2], dtype=np.int64))
    np.testing.assert_allclose(mu, [0.0, 2.0, 5.0])
    np.testing.assert_allclose(min_curve, [0.0, 1.0, 3.0])
    np.testing.assert_allclose(max_curve, [0.0, 3.0, 7.0])


def test_figures_create_missing_output_directory(tmp_path: Path, monkeypatch) -> None:
    from experiments import plot_figures as plots

    _write_json(
        tmp_path
        / "performances_Breast-Cancer-Wisconsin_estimators100_depth5_seed1.json",
        [
            {"cfmaps_build_time": 1.0},
            {"cfmaps_explain_time": 0.1, "cfmaps_cost": 1.0, "cfmaps_valid": True},
            {"cfmaps_explain_time": 0.2, "cfmaps_cost": 1.0, "cfmaps_valid": True},
        ],
    )
    configs, points = build_raw_result_frames(tmp_path)
    for plot in (
        plots.plot_cumtime_vs_numcf,
        plots.plot_total_time1000_vs_estimators,
        plots.plot_total_time1000_vs_depth_fixed_estimators,
    ):
        output = tmp_path / plot.__name__ / "figures"
        monkeypatch.setattr(plots, "FIG_DIR", output)
        plot(configs, points)
        assert list(output.glob("*.pdf"))
