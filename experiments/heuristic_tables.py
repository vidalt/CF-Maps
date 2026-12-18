from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np

from experiments.parameters import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    MAX_DEPTHS,
    METHOD_LABELS,
    N_ESTIMATORS,
)
from experiments.parameters import (
    HEURISTIC_TABLE_DATASETS as TABLE_DATASETS,
)
from experiments.parameters import (
    HEURISTIC_TABLE_METHODS as TABLE_METHODS,
)
from experiments.parameters import RESULTS_DIR as DEFAULT_RESULTS_ROOT
from experiments.parameters import TABLES_DIR as DEFAULT_OUTPUT_DIR
from experiments.plot_figures import (
    _config_slice,
    _failure_pct,
    _fmt_table_value,
    _table_distance_ratio_vs_optimal,
    build_raw_result_frames,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def _fmt_fail_pct(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{value:.1f}"


def _row_metrics(
    df_cfg,
    df_points,
    *,
    dataset: str,
    n_estimators: int,
    max_depth: int,
) -> dict[str, dict[str, float]]:
    sub_cfg, sub_pts = _config_slice(
        df_cfg, df_points, dataset, n_estimators, max_depth
    )
    if sub_pts.empty:
        return {
            method: {"distance_ratio": float("nan"), "fail_pct": float("nan")}
            for method in TABLE_METHODS
        }

    return {
        method: {
            "distance_ratio": _table_distance_ratio_vs_optimal(sub_pts, method),
            "fail_pct": _failure_pct(sub_pts, method),
        }
        for method in TABLE_METHODS
    }


def make_heuristic_d_fail_table_latex(
    df_cfg,
    df_points,
    *,
    varying_label: str,
    varying_values: tuple[int, ...],
    fixed_n_estimators: int | None = None,
    fixed_max_depth: int | None = None,
) -> str:
    if (fixed_n_estimators is None) == (fixed_max_depth is None):
        raise ValueError(
            "Exactly one of fixed_n_estimators or fixed_max_depth must be provided."
        )

    column_spec = "ll" + "rr" * len(TABLE_METHODS)
    lines: list[str] = []
    lines.append(r"\begin{tabular}{" + column_spec + "}")
    lines.append(r"\toprule")
    lines.append(
        r"Dataset & "
        + varying_label
        + " & "
        + " & ".join(
            rf"\multicolumn{{2}}{{c}}{{{METHOD_LABELS[method]}}}"
            for method in TABLE_METHODS
        )
        + r" \\"
    )
    cmidrules: list[str] = []
    start_col = 3
    for _ in TABLE_METHODS:
        end_col = start_col + 1
        cmidrules.append(rf"\cmidrule(lr){{{start_col}-{end_col}}}")
        start_col = end_col + 1
    lines.append("".join(cmidrules))
    lines.append(
        r" &  & " + " & ".join(r"$D$ & \%Fail" for _ in TABLE_METHODS) + r" \\"
    )
    lines.append(r"\midrule")

    for dataset, dataset_label in TABLE_DATASETS:
        for row_idx, varying_value in enumerate(varying_values):
            n_estimators = (
                int(varying_value)
                if fixed_n_estimators is None
                else int(fixed_n_estimators)
            )
            max_depth = (
                int(varying_value) if fixed_max_depth is None else int(fixed_max_depth)
            )
            metrics = _row_metrics(
                df_cfg,
                df_points,
                dataset=dataset,
                n_estimators=n_estimators,
                max_depth=max_depth,
            )
            row = [
                dataset_label if row_idx == 0 else "",
                str(int(varying_value)),
            ]
            for method in TABLE_METHODS:
                row.append(_fmt_table_value(metrics[method]["distance_ratio"]))
                row.append(_fmt_fail_pct(metrics[method]["fail_pct"]))
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\midrule")

    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def write_heuristic_d_fail_tables(
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df_cfg, df_points = build_raw_result_frames(results_root, paper_slices=True)

    depth_table = "\n".join(
        [
            r"% Heuristic distance ratio and failure rate",
            rf"% fixed n\_estimators = {DEFAULT_N_ESTIMATORS}",
            r"% $D$ is the summed valid CF cost divided by summed optimal cost.",
            r"% EECE uses the recorded LiRE fallback when its raw counterfactual is invalid.",
            make_heuristic_d_fail_table_latex(
                df_cfg,
                df_points,
                varying_label="Depth",
                varying_values=tuple(int(depth) for depth in MAX_DEPTHS),
                fixed_n_estimators=DEFAULT_N_ESTIMATORS,
            ),
        ]
    )
    trees_table = "\n".join(
        [
            r"% Heuristic distance ratio and failure rate",
            rf"% fixed max\_depth = {DEFAULT_MAX_DEPTH}",
            r"% $D$ is the summed valid CF cost divided by summed optimal cost.",
            r"% EECE uses the recorded LiRE fallback when its raw counterfactual is invalid.",
            make_heuristic_d_fail_table_latex(
                df_cfg,
                df_points,
                varying_label=r"\#Trees",
                varying_values=tuple(
                    int(n_estimators) for n_estimators in N_ESTIMATORS
                ),
                fixed_max_depth=DEFAULT_MAX_DEPTH,
            ),
        ]
    )

    depth_path = output_dir / "heuristic_d_fail_vs_depth_estim100.tex"
    trees_path = output_dir / "heuristic_d_fail_vs_trees_depth5.tex"
    depth_path.write_text(depth_table, encoding="utf-8")
    trees_path.write_text(trees_table, encoding="utf-8")
    return depth_path, trees_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate LaTeX tables for heuristic methods with distance ratio ($D$) "
            "and failure rate."
        )
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help=f"Directory containing performances_*.json files. Default: {DEFAULT_RESULTS_ROOT}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where the LaTeX tables are written. Default: {DEFAULT_OUTPUT_DIR}",
    )
    args = parser.parse_args()

    depth_path, trees_path = write_heuristic_d_fail_tables(
        results_root=args.results_root,
        output_dir=args.output_dir,
    )
    print(f"Wrote {depth_path}")
    print(f"Wrote {trees_path}")


if __name__ == "__main__":
    main()
