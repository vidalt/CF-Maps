from __future__ import annotations

import json
from pathlib import Path

from experiments.heuristic_tables import (
    make_heuristic_d_fail_table_latex,
    write_heuristic_d_fail_tables,
)
from experiments.plot_figures import build_raw_result_frames


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_make_heuristic_d_fail_table_latex_uses_distance_ratio(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth5_seed1.json",
        [
            {
                "selected_methods": ["mip", "cfmaps", "lire", "ftweak", "dice", "eece"],
                "mip_build_time": 1.0,
                "cfmaps_build_time": 1.5,
                "lire_build_time": 2.0,
                "ftweak_build_time": 3.0,
                "dice_build_time": 4.0,
                "eece_build_time": 4.5,
            },
            {
                "query": [0.0, 1.0],
                "mip_cost": 4.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [1.0, 0.0],
                "cfmaps_cost": 4.0,
                "cfmaps_explain_time": 0.15,
                "cfmaps_valid": True,
                "cfmaps_cf": [1.0, 0.0],
                "lire_cost": 5.0,
                "lire_explain_time": 0.2,
                "lire_valid": True,
                "lire_cf": [1.0, 0.0],
                "ftweak_cost": 6.0,
                "ftweak_explain_time": 0.3,
                "ftweak_valid": False,
                "ftweak_cf": None,
                "dice_cost": 7.0,
                "dice_explain_time": 0.4,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
                "eece_cost": 8.0,
                "eece_explain_time": 0.5,
                "eece_valid": True,
                "eece_cf": [1.0, 0.0],
            },
            {
                "query": [1.0, 0.0],
                "mip_cost": 2.0,
                "mip_explain_time": 0.1,
                "mip_valid": True,
                "mip_cf": [0.0, 1.0],
                "cfmaps_cost": 2.0,
                "cfmaps_explain_time": 0.15,
                "cfmaps_valid": True,
                "cfmaps_cf": [0.0, 1.0],
                "lire_cost": 3.0,
                "lire_explain_time": 0.2,
                "lire_valid": True,
                "lire_cf": [0.0, 1.0],
                "ftweak_cost": 4.0,
                "ftweak_explain_time": 0.3,
                "ftweak_valid": False,
                "ftweak_cf": None,
                "dice_cost": 5.0,
                "dice_explain_time": 0.4,
                "dice_valid": True,
                "dice_cf": [0.0, 1.0],
                "eece_cost": 99.0,
                "eece_explain_time": 0.5,
                "eece_valid": False,
                "eece_cf": None,
            },
        ],
    )

    df_cfg, df_points = build_raw_result_frames(results_dir)
    table = make_heuristic_d_fail_table_latex(
        df_cfg,
        df_points,
        varying_label="Depth",
        varying_values=(5,),
        fixed_n_estimators=100,
    )

    assert r"$D$" in table
    assert r"$G$" not in table
    assert r"\%Fail" in table
    assert "DiCE" in table
    assert r"\multicolumn{2}{c}{EECE}" in table
    assert r"\cmidrule(lr){9-10}" in table
    assert (
        "Breast-Cancer (BC) & 5 & NA & 100.0 & 1.3 & 0.0 & 2.0 & 0.0 & 2.0 & 50.0"
        in table
    )


def test_make_heuristic_d_fail_table_falls_back_to_cfmaps_when_mip_is_missing(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    dataset = "Pima-Diabetes"

    _write_json(
        results_dir / f"performances_{dataset}_estimators100_depth7_seed1.json",
        [
            {
                "selected_methods": ["mip", "cfmaps", "lire", "ftweak", "dice"],
                "cfmaps_build_time": 1.5,
                "lire_build_time": 2.0,
                "ftweak_build_time": 3.0,
                "dice_build_time": 4.0,
            },
            {
                "query": [0.0, 1.0],
                "cfmaps_cost": 4.0,
                "cfmaps_explain_time": 0.15,
                "cfmaps_valid": True,
                "cfmaps_cf": [1.0, 0.0],
                "lire_cost": 5.0,
                "lire_explain_time": 0.2,
                "lire_valid": True,
                "lire_cf": [1.0, 0.0],
                "ftweak_cost": 6.0,
                "ftweak_explain_time": 0.3,
                "ftweak_valid": True,
                "ftweak_cf": [1.0, 0.0],
                "dice_cost": 7.0,
                "dice_explain_time": 0.4,
                "dice_valid": True,
                "dice_cf": [1.0, 0.0],
            },
            {
                "query": [1.0, 0.0],
                "cfmaps_cost": 2.0,
                "cfmaps_explain_time": 0.15,
                "cfmaps_valid": True,
                "cfmaps_cf": [0.0, 1.0],
                "lire_cost": 3.0,
                "lire_explain_time": 0.2,
                "lire_valid": True,
                "lire_cf": [0.0, 1.0],
                "ftweak_cost": 4.0,
                "ftweak_explain_time": 0.3,
                "ftweak_valid": True,
                "ftweak_cf": [0.0, 1.0],
                "dice_cost": 5.0,
                "dice_explain_time": 0.4,
                "dice_valid": True,
                "dice_cf": [0.0, 1.0],
            },
        ],
    )

    df_cfg, df_points = build_raw_result_frames(results_dir)
    table = make_heuristic_d_fail_table_latex(
        df_cfg,
        df_points,
        varying_label="Depth",
        varying_values=(7,),
        fixed_n_estimators=100,
    )

    assert "Pima-Diabetes (PD) & 7 & 1.7 & 0.0 & 1.3 & 0.0 & 2.0 & 0.0" in table


def test_write_heuristic_d_fail_tables_writes_both_outputs(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "tables"
    results_dir.mkdir()
    dataset = "Breast-Cancer-Wisconsin"

    for depth in (2, 3, 4, 5, 6, 7):
        _write_json(
            results_dir
            / f"performances_{dataset}_estimators100_depth{depth}_seed1.json",
            [
                {
                    "selected_methods": ["mip", "cfmaps", "lire", "ftweak", "dice"],
                    "mip_build_time": 1.0,
                    "cfmaps_build_time": 1.5,
                    "lire_build_time": 2.0,
                    "ftweak_build_time": 3.0,
                    "dice_build_time": 4.0,
                },
                {
                    "query": [0.0, 1.0],
                    "mip_cost": 1.0,
                    "mip_explain_time": 0.1,
                    "mip_valid": True,
                    "mip_cf": [1.0, 0.0],
                    "cfmaps_cost": 1.0,
                    "cfmaps_explain_time": 0.15,
                    "cfmaps_valid": True,
                    "cfmaps_cf": [1.0, 0.0],
                    "lire_cost": 1.0,
                    "lire_explain_time": 0.2,
                    "lire_valid": True,
                    "lire_cf": [1.0, 0.0],
                    "ftweak_cost": 2.0,
                    "ftweak_explain_time": 0.3,
                    "ftweak_valid": True,
                    "ftweak_cf": [1.0, 0.0],
                    "dice_cost": 2.0,
                    "dice_explain_time": 0.4,
                    "dice_valid": True,
                    "dice_cf": [1.0, 0.0],
                },
            ],
        )
    for n_estimators in (5, 10, 20, 50, 100):
        _write_json(
            results_dir
            / f"performances_{dataset}_estimators{n_estimators}_depth5_seed1.json",
            [
                {
                    "selected_methods": ["mip", "cfmaps", "lire", "ftweak", "dice"],
                    "mip_build_time": 1.0,
                    "cfmaps_build_time": 1.5,
                    "lire_build_time": 2.0,
                    "ftweak_build_time": 3.0,
                    "dice_build_time": 4.0,
                },
                {
                    "query": [0.0, 1.0],
                    "mip_cost": 1.0,
                    "mip_explain_time": 0.1,
                    "mip_valid": True,
                    "mip_cf": [1.0, 0.0],
                    "cfmaps_cost": 1.0,
                    "cfmaps_explain_time": 0.15,
                    "cfmaps_valid": True,
                    "cfmaps_cf": [1.0, 0.0],
                    "lire_cost": 1.0,
                    "lire_explain_time": 0.2,
                    "lire_valid": True,
                    "lire_cf": [1.0, 0.0],
                    "ftweak_cost": 2.0,
                    "ftweak_explain_time": 0.3,
                    "ftweak_valid": True,
                    "ftweak_cf": [1.0, 0.0],
                    "dice_cost": 2.0,
                    "dice_explain_time": 0.4,
                    "dice_valid": True,
                    "dice_cf": [1.0, 0.0],
                },
            ],
        )

    depth_path, trees_path = write_heuristic_d_fail_tables(
        results_root=results_dir,
        output_dir=out_dir,
    )

    assert depth_path.exists()
    assert trees_path.exists()
    assert "DiCE" in depth_path.read_text(encoding="utf-8")
    assert r"fixed n\_estimators = 100" in depth_path.read_text(encoding="utf-8")
    assert r"fixed max\_depth = 5" in trees_path.read_text(encoding="utf-8")
    assert depth_path.name == "heuristic_d_fail_vs_depth_estim100.tex"
    assert trees_path.name == "heuristic_d_fail_vs_trees_depth5.tex"
