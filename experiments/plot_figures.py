from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from experiments.parameters import (
    COST_EQUALITY_ATOL,
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_LINESTYLES,
    METHOD_MATCH_ORDER,
    METHOD_ORDER,
    METHODS_WITHOUT_BUILD,
    NUMCF_SHUFFLE_SEED,
    SCALABILITY_METHODS,
    TABLE1_DATASET_LABELS,
    TABLE1_DATASET_ORDER,
    TABLE1_ERROR_METRICS,
)
from experiments.parameters import FIGURES_DIR as FIG_DIR
from experiments.parameters import RESULTS_DIR as RESULTS_ROOT
from experiments.parameters import TABLES_DIR as TABLE_DIR

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

from experiments.helpers import (
    BenchmarkResultRun,
    experiment_result_filename,
    finite_float,
    load_benchmark_result_runs,
    mean_std,
    read_json,
)
from experiments.parameters import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    N_SAMPLES,
)


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def save_fig(fig: plt.Figure, path_pdf: Path) -> None:  # type: ignore[type-arg]
    path_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path_pdf)
    plt.close(fig)


def _method_key(method: str, suffix: str) -> str:
    return f"{method}_{suffix}"


def _key_method(key: str) -> str | None:
    for method in METHOD_MATCH_ORDER:
        if key.startswith(f"{method}_"):
            return method
    return None


def _infer_methods(run: BenchmarkResultRun) -> tuple[str, ...]:
    methods: set[str] = set()
    selected = run.global_metrics.get("selected_methods")
    if isinstance(selected, list):
        methods.update(
            str(method)
            for method in selected
            if isinstance(method, str) and method in METHOD_LABELS
        )

    for key in run.global_metrics:
        method = _key_method(key)
        if method is not None:
            methods.add(method)
    for point in run.points:
        for key in point:
            method = _key_method(key)
            if method is not None:
                methods.add(method)

    return tuple(method for method in METHOD_MATCH_ORDER if method in methods)


def _experiment_extraction_time(run: BenchmarkResultRun) -> float | None:
    exp_path = run.path.with_name(
        experiment_result_filename(
            run.dataset, run.n_estimators, run.max_depth, run.seed
        )
    )
    if not exp_path.exists():
        return None
    payload = read_json(exp_path)
    if isinstance(payload, dict):
        return finite_float(payload.get("extraction_time"))
    if isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, dict) and "extraction_time" in entry:
                return finite_float(entry.get("extraction_time"))
    return None


def build_raw_result_frames(
    results_root: Path = RESULTS_ROOT, *, paper_slices: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = load_benchmark_result_runs(results_root, paper_slices=paper_slices)
    cfg_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []

    for run in runs:
        methods = _infer_methods(run)
        cfg_row: dict[str, Any] = {
            "dataset": run.dataset,
            "n_estimators": run.n_estimators,
            "max_depth": run.max_depth,
            "seed": run.seed,
            "selected_methods": json.dumps(list(methods)),
        }
        cfg_row.update(run.global_metrics)
        if "cfmaps" in methods:
            extraction_time = _experiment_extraction_time(run)
            if extraction_time is not None:
                build_time = finite_float(cfg_row.get("cfmaps_build_time"))
                cfg_row["cfmaps_build_time"] = (
                    float(extraction_time)
                    if build_time is None
                    else float(build_time + extraction_time)
                )
        if "ftweak" in methods:
            cfg_row.setdefault("ftweak_build_time", 0.0)
            cfg_row.setdefault("ftweak_build_error", None)
        cfg_rows.append(cfg_row)

        for point_idx, point in enumerate(run.points):
            point_row = {
                "dataset": run.dataset,
                "n_estimators": run.n_estimators,
                "max_depth": run.max_depth,
                "seed": run.seed,
                "point_idx": point_idx,
            }
            if paper_slices:
                # Tables only need to distinguish missing CFs from returned vectors.
                for key, value in point.items():
                    if key.endswith("_cf"):
                        point_row[key] = None if value is None else True
                    elif key.endswith(("_cost", "_valid", "_explain_time")):
                        point_row[key] = value
            else:
                point_row.update(point)
            point_rows.append(point_row)

    df_cfg = pd.DataFrame(cfg_rows)
    df_points = pd.DataFrame(point_rows)
    for frame in (df_cfg, df_points):
        for column in ("n_estimators", "max_depth", "seed"):
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(
                    "Int64"
                )
    if "point_idx" in df_points.columns:
        df_points["point_idx"] = pd.to_numeric(
            df_points["point_idx"], errors="coerce"
        ).astype("Int64")
    return df_cfg, df_points


def _finite_values(frame: pd.DataFrame, column: str) -> list[float]:
    if column not in frame.columns:
        return []
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)].astype(float).tolist()


def _method_has_points(frame: pd.DataFrame, method: str) -> bool:
    prefix = f"{method}_"
    return any(column.startswith(prefix) for column in frame.columns)


def _build_time_for_cfg(cfg_row: pd.Series, method: str) -> float:
    if method in METHODS_WITHOUT_BUILD:
        return 0.0
    value = finite_float(cfg_row.get(_method_key(method, "build_time")))
    return float(value) if value is not None else 0.0


def _build_time_mu_sd(sub_cfg: pd.DataFrame, method: str) -> tuple[float, float]:
    if method in METHODS_WITHOUT_BUILD:
        return 0.0, 0.0
    if method == "eece":
        # Table 1 assumes LiRE is prepared by default, even without a fallback.
        values = []
        for _, row in sub_cfg.iterrows():
            raw = finite_float(row.get("eece_raw_build_time"))
            if raw is None:
                raw = finite_float(row.get("eece_build_time"))
            lire = finite_float(row.get("lire_build_time"))
            if raw is not None and lire is not None:
                values.append(raw + lire)
        return mean_std(values)
    values = _finite_values(sub_cfg, _method_key(method, "build_time"))
    return mean_std(values)


def total_time_k_values_for_method(
    sub_cfg: pd.DataFrame,
    sub_pts: pd.DataFrame,
    method: str,
    k: int = N_SAMPLES,
    include_build_time: bool = True,
) -> list[float]:
    time_col = _method_key(method, "explain_time")
    if time_col not in sub_pts.columns:
        return []

    totals: list[float] = []
    for seed, seed_pts in sub_pts.groupby("seed", dropna=True):
        seed_times = (
            pd.to_numeric(seed_pts.sort_values("point_idx")[time_col], errors="coerce")
            .to_numpy(dtype=float)
            .astype(float)
        )
        seed_times = seed_times[np.isfinite(seed_times)]
        if seed_times.size == 0:
            continue

        build_time = 0.0
        if include_build_time:
            cfg_seed = sub_cfg[sub_cfg["seed"] == seed]
            if not cfg_seed.empty:
                build_time = _build_time_for_cfg(cfg_seed.iloc[0], method)

        totals.append(float(build_time + np.sum(seed_times[: int(k)])))
    return totals


def total_time_k_mu_sd_for_method(
    sub_cfg: pd.DataFrame,
    sub_pts: pd.DataFrame,
    method: str,
    k: int = N_SAMPLES,
    include_build_time: bool = True,
) -> tuple[float, float]:
    return mean_std(
        total_time_k_values_for_method(
            sub_cfg, sub_pts, method, k=k, include_build_time=include_build_time
        )
    )


def _ordered_seed_points(
    seed_pts: pd.DataFrame, *, shuffle_seed: int | None = None
) -> pd.DataFrame:
    ordered = seed_pts.sort_values("point_idx")
    if shuffle_seed is None or len(ordered) <= 1:
        return ordered
    rng = np.random.default_rng(int(shuffle_seed))
    return ordered.iloc[rng.permutation(len(ordered))]


def cumulative_time_mu_sd_for_method(
    sub_cfg: pd.DataFrame,
    sub_pts: pd.DataFrame,
    method: str,
    include_build_time: bool = True,
    shuffle_seed: int | None = None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    x, matrix = _cumulative_time_matrix_for_method(
        sub_cfg,
        sub_pts,
        method,
        include_build_time=include_build_time,
        shuffle_seed=shuffle_seed,
    )
    if x.size == 0:
        empty_f = np.asarray([], dtype=np.float64)
        return x, empty_f, empty_f

    mu = np.nanmean(matrix, axis=0)
    sd = np.nanstd(matrix, axis=0, ddof=1) if len(matrix) > 1 else np.zeros(len(x))
    return x, mu, sd


def cumulative_time_mu_min_max_for_method(
    sub_cfg: pd.DataFrame,
    sub_pts: pd.DataFrame,
    method: str,
    include_build_time: bool = True,
    shuffle_seed: int | None = None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    x, matrix = _cumulative_time_matrix_for_method(
        sub_cfg,
        sub_pts,
        method,
        include_build_time=include_build_time,
        shuffle_seed=shuffle_seed,
    )
    if x.size == 0:
        empty_f = np.asarray([], dtype=np.float64)
        return x, empty_f, empty_f, empty_f

    mu = np.nanmean(matrix, axis=0)
    min_curve = np.nanmin(matrix, axis=0)
    max_curve = np.nanmax(matrix, axis=0)
    return x, mu, min_curve, max_curve


def _cumulative_time_matrix_for_method(
    sub_cfg: pd.DataFrame,
    sub_pts: pd.DataFrame,
    method: str,
    include_build_time: bool = True,
    shuffle_seed: int | None = None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    time_col = _method_key(method, "explain_time")
    if time_col not in sub_pts.columns:
        empty_i = np.asarray([], dtype=np.int64)
        empty_f = np.asarray([], dtype=np.float64)
        return empty_i, empty_f

    curves: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    max_len = 0
    for seed, seed_pts in sub_pts.groupby("seed", dropna=True):
        seed_pts = _ordered_seed_points(seed_pts, shuffle_seed=shuffle_seed)
        times = (
            pd.to_numeric(seed_pts[time_col], errors="coerce")
            .to_numpy(dtype=float)
            .astype(float)
        )
        times = times[np.isfinite(times)]
        if times.size == 0:
            continue

        build_time = 0.0
        if include_build_time:
            cfg_seed = sub_cfg[sub_cfg["seed"] == seed]
            if not cfg_seed.empty:
                build_time = _build_time_for_cfg(cfg_seed.iloc[0], method)

        curve = np.concatenate(
            [
                np.asarray([build_time], dtype=np.float64),
                build_time + np.cumsum(times),
            ]
        )
        curves.append(curve)
        max_len = max(max_len, len(curve))

    if not curves:
        empty_i = np.asarray([], dtype=np.int64)
        empty_f = np.asarray([], dtype=np.float64)
        return empty_i, empty_f

    matrix = np.full((len(curves), max_len), np.nan, dtype=np.float64)
    for row_idx, curve in enumerate(curves):
        matrix[row_idx, : len(curve)] = curve
    x = np.arange(max_len, dtype=np.int64)
    return x, matrix


def _overall_cost_mu_sd_for_method(
    sub_pts: pd.DataFrame,
    method: str,
    *,
    valid_only: bool = False,
) -> tuple[float, float]:
    if valid_only:
        if _method_key(method, "valid") not in sub_pts.columns:
            return float("nan"), float("nan")
        sub_pts = _valid_cf_rows(sub_pts, method)
    return mean_std(_finite_values(sub_pts, _method_key(method, "cost")))


def _point_has_valid_cf(point: pd.Series, method: str) -> bool:
    if point.get(_method_key(method, "valid")) is not True:
        return False
    cf_col = _method_key(method, "cf")
    if cf_col in point.index and point.get(cf_col) is None:
        return False
    return True


def _valid_cf_rows(sub_pts: pd.DataFrame, method: str) -> pd.DataFrame:
    if sub_pts.empty:
        return sub_pts
    valid_mask = sub_pts.apply(lambda point: _point_has_valid_cf(point, method), axis=1)
    return sub_pts[valid_mask]


def _costs_are_equal(
    left: float, right: float, *, atol: float = COST_EQUALITY_ATOL
) -> bool:
    return abs(left - right) < atol


def _paired_error_values_vs_mip(
    sub_pts: pd.DataFrame,
    method: str,
    *,
    valid_only: bool = True,
) -> list[float]:
    if method == "mip":
        errors: list[float] = []
        for _, point in sub_pts.iterrows():
            if valid_only and not _point_has_valid_cf(point, "mip"):
                continue
            if finite_float(point.get("mip_cost")) is None:
                continue
            errors.append(0.0)
        return errors

    method_cost_col = _method_key(method, "cost")
    if method_cost_col not in sub_pts.columns or "mip_cost" not in sub_pts.columns:
        return []

    errors: list[float] = []
    for _, point in sub_pts.iterrows():
        if valid_only and not _point_has_valid_cf(point, "mip"):
            continue
        if valid_only and not _point_has_valid_cf(point, method):
            continue
        method_cost = finite_float(point.get(method_cost_col))
        mip_cost = finite_float(point.get("mip_cost"))
        if method_cost is None or mip_cost is None:
            continue
        if _costs_are_equal(method_cost, mip_cost):
            errors.append(0.0)
            continue
        errors.append(float(method_cost - mip_cost))
    return errors


def _paired_error_mu_sd_vs_mip(
    sub_pts: pd.DataFrame,
    method: str,
    *,
    valid_only: bool = True,
) -> tuple[float, float]:
    return mean_std(_paired_error_values_vs_mip(sub_pts, method, valid_only=valid_only))


def _failure_pct(sub_pts: pd.DataFrame, method: str) -> float:
    valid_col = _method_key(method, "valid")
    if valid_col not in sub_pts.columns:
        return float("nan")
    method_rows = sub_pts.dropna(
        how="all",
        subset=[
            column for column in sub_pts.columns if column.startswith(f"{method}_")
        ],
    )
    if method_rows.empty:
        return float("nan")
    failures = sum(
        not _point_has_valid_cf(point, method) for _, point in method_rows.iterrows()
    )
    return 100.0 * float(failures) / float(len(method_rows))


def _fmt_table_value(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    rounded = round(value, 1)
    if rounded == 0.0:
        return "0.0"
    return f"{rounded:.1f}"


def _method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _table_metrics_for_method(method: str) -> tuple[str, ...]:
    if method in {"ftweak", "dice"}:
        return ("t1000", "fail_pct", "distance_ratio")
    return ("t0", "t1000", "fail_pct", "distance_ratio")


def _table_metric_label(metric: str) -> str:
    if metric == "t0":
        return r"$T_P$"
    if metric == "t1000":
        return r"$T_{1000}$"
    if metric == "fail_pct":
        return r"\%F"
    if metric == "distance_ratio":
        return r"$D$"
    raise ValueError(f"Unsupported table metric: {metric}")


def _validate_table1_error_metric(error_metric: str) -> str:
    if error_metric not in TABLE1_ERROR_METRICS:
        supported = ", ".join(TABLE1_ERROR_METRICS)
        raise ValueError(
            f"Unsupported table error metric: {error_metric!r}. Supported values: {supported}."
        )
    return error_metric


def _paired_error_totals_vs_mip(
    sub_pts: pd.DataFrame,
    method: str,
    *,
    valid_only: bool = True,
) -> tuple[float, float]:
    if method in {"mip", "cfmaps"}:
        return float("nan"), float("nan")

    method_cost_col = _method_key(method, "cost")
    if method_cost_col not in sub_pts.columns or "mip_cost" not in sub_pts.columns:
        return float("nan"), float("nan")

    error_sum = 0.0
    optimal_cost_sum = 0.0
    matched_any = False
    for _, point in sub_pts.iterrows():
        if valid_only and not _point_has_valid_cf(point, "mip"):
            continue
        if valid_only and not _point_has_valid_cf(point, method):
            continue
        method_cost = finite_float(point.get(method_cost_col))
        mip_cost = finite_float(point.get("mip_cost"))
        if method_cost is None or mip_cost is None:
            continue
        error = (
            0.0 if _costs_are_equal(method_cost, mip_cost) else method_cost - mip_cost
        )
        error_sum += float(error)
        optimal_cost_sum += float(mip_cost)
        matched_any = True

    if not matched_any:
        return float("nan"), float("nan")
    return float(error_sum), float(optimal_cost_sum)


def _explicit_optimal_cost_for_point(point: pd.Series, method: str) -> float | None:
    for cost_col in (
        _method_key(method, "optimal_cost"),
        _method_key(method, "opitmal_cost"),
        "cf_optimal_cost",
        "cf_opitmal_cost",
    ):
        optimal_cost = finite_float(point.get(cost_col))
        if optimal_cost is not None:
            return float(optimal_cost)
    return None


def _has_valid_cost_for_method(sub_pts: pd.DataFrame, method: str) -> bool:
    cost_col = _method_key(method, "cost")
    if cost_col not in sub_pts.columns:
        return False
    for _, point in sub_pts.iterrows():
        if not _point_has_valid_cf(point, method):
            continue
        if finite_float(point.get(cost_col)) is not None:
            return True
    return False


def _optimal_cost_for_point(
    point: pd.Series,
    method: str,
    *,
    baseline_method: str,
) -> float | None:
    explicit_optimal_cost = _explicit_optimal_cost_for_point(point, method)
    if explicit_optimal_cost is not None:
        return explicit_optimal_cost

    if not _point_has_valid_cf(point, baseline_method):
        return None
    baseline_cost = finite_float(point.get(_method_key(baseline_method, "cost")))
    return float(baseline_cost) if baseline_cost is not None else None


def _table_distance_ratio_vs_optimal(sub_pts: pd.DataFrame, method: str) -> float:
    method_cost_col = _method_key(method, "cost")
    if method_cost_col not in sub_pts.columns:
        return float("nan")

    baseline_method = "mip" if _has_valid_cost_for_method(sub_pts, "mip") else "cfmaps"
    cost_sum = 0.0
    optimal_cost_sum = 0.0
    matched_any = False
    for _, point in sub_pts.iterrows():
        if not _point_has_valid_cf(point, method):
            continue
        method_cost = finite_float(point.get(method_cost_col))
        optimal_cost = _optimal_cost_for_point(
            point, method, baseline_method=baseline_method
        )
        if method_cost is None or optimal_cost is None:
            continue
        cost_sum += float(method_cost)
        optimal_cost_sum += float(optimal_cost)
        matched_any = True

    if not matched_any:
        return float("nan")
    if not np.isfinite(optimal_cost_sum) or _costs_are_equal(optimal_cost_sum, 0.0):
        return float("nan")
    return float(cost_sum / optimal_cost_sum)


def _config_slice(
    df_cfg: pd.DataFrame,
    df_points: pd.DataFrame,
    dataset: str,
    n_estimators: int,
    max_depth: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = df_cfg[
        (df_cfg["dataset"] == dataset)
        & (df_cfg["n_estimators"] == int(n_estimators))
        & (df_cfg["max_depth"] == int(max_depth))
    ].copy()
    pts = df_points[
        (df_points["dataset"] == dataset)
        & (df_points["n_estimators"] == int(n_estimators))
        & (df_points["max_depth"] == int(max_depth))
    ].copy()
    return cfg, pts


def _time_panel_figure(
    panel_count: int,
) -> tuple[plt.Figure, np.ndarray[Any, np.dtype[Any]]]:
    panel_width = 2.2
    panel_height = 1.5 * panel_width
    fig_width = 4.6 if panel_count == 1 else max(11.0, panel_width * panel_count + 1.8)
    fig_height = panel_height + 1.6
    fig, axes = plt.subplots(
        1,
        panel_count,
        figsize=(fig_width, fig_height),
        sharey=True,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    return fig, axes.ravel()


def _style_time_axis(
    ax: plt.Axes,
    dataset: str,
    *,
    logxscale: bool = False,
    logyscale: bool,
) -> None:
    ax.set_facecolor("#fbfcff")
    ax.set_title(
        TABLE1_DATASET_LABELS.get(dataset, dataset),
        fontsize=14,
        fontweight="bold",
        pad=8,
    )
    ax.set_box_aspect(1.5)
    if logxscale:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,)))
    if logyscale:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.grid(True, which="major", color="#d7dce5", linewidth=0.75, alpha=0.85)
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.2, length=4.5)
    ax.tick_params(
        axis="both",
        which="minor",
        bottom=False,
        top=False,
        left=False,
        right=False,
        length=0,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#5f6878")
        ax.spines[spine].set_linewidth(1.5)


def _add_top_time_label(axes: np.ndarray[Any, np.dtype[Any]]) -> None:
    for ax in axes:
        if ax.get_visible():
            ax.text(
                -0.08,
                1.03,
                "T(s)",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=14,
            )
            return


def _add_time_legend(
    fig: plt.Figure,
    legend_entries: dict[str, Any],
) -> None:
    if not legend_entries:
        return
    legend = fig.legend(
        list(legend_entries.values()),
        list(legend_entries.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=min(3, len(legend_entries)) if len(fig.axes) == 1 else len(legend_entries),
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        fontsize=10 if len(fig.axes) == 1 else 14,
        handlelength=2.5,
        columnspacing=1.15,
        borderpad=0.35,
    )
    legend.get_frame().set_edgecolor("#d7dce5")
    legend.get_frame().set_linewidth(0.8)
    legend.get_frame().set_facecolor("white")


def _plot_time_series(
    ax: plt.Axes,
    x: np.ndarray[Any, np.dtype[np.int64]],
    y: np.ndarray[Any, np.dtype[np.float64]],
    method: str,
    *,
    marker: str | None = None,
) -> Any:
    return ax.plot(
        x,
        y,
        label=_method_label(method),
        color=METHOD_COLORS.get(method),
        linestyle=METHOD_LINESTYLES.get(method, "-"),
        linewidth=2.4,
        marker=marker,
        markersize=6 if marker is not None else None,
        markeredgewidth=0.0 if marker is not None else None,
        solid_capstyle="round",
        dash_capstyle="round",
        zorder=3,
    )[0]


def plot_cumtime_vs_numcf(
    df_cfg: pd.DataFrame,
    df_points: pd.DataFrame,
    include_build_time: bool = True,
    loglog: bool = False,
    logyscale: bool = True,
    add_std: bool = False,
) -> None:
    configs: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for dataset in TABLE1_DATASET_ORDER:
        sub_cfg, sub_pts = _config_slice(
            df_cfg, df_points, dataset, DEFAULT_N_ESTIMATORS, DEFAULT_MAX_DEPTH
        )
        if sub_cfg.empty or sub_pts.empty:
            continue
        configs.append((dataset, sub_cfg, sub_pts))

    if not configs:
        return

    fig, axes = _time_panel_figure(len(configs))
    legend_entries: dict[str, Any] = {}
    plotted_any = False

    for ax, (dataset, sub_cfg, sub_pts) in zip(axes, configs):
        panel_plotted = False
        for method in METHOD_ORDER:
            if not _method_has_points(sub_pts, method):
                continue
            x, mu, min_curve, max_curve = cumulative_time_mu_min_max_for_method(
                sub_cfg,
                sub_pts,
                method,
                include_build_time=include_build_time,
                shuffle_seed=NUMCF_SHUFFLE_SEED,
            )
            if x.size == 0:
                continue

            line_mask = np.isfinite(mu)
            if loglog:
                line_mask &= x > 0
            if loglog or logyscale:
                line_mask &= mu > 0.0
            if not np.any(line_mask):
                continue

            line = _plot_time_series(ax, x[line_mask], mu[line_mask], method)
            legend_entries.setdefault(_method_label(method), line)
            if add_std:
                fill_mask = np.isfinite(min_curve) & np.isfinite(max_curve)
                if loglog:
                    fill_mask &= x > 0
                if loglog or logyscale:
                    fill_mask &= (min_curve > 0.0) & (max_curve > 0.0)
                ax.fill_between(
                    x[fill_mask],
                    min_curve[fill_mask],
                    max_curve[fill_mask],
                    color=line.get_color(),
                    alpha=0.16,
                    linewidth=0.0,
                    zorder=2,
                )
            panel_plotted = True
            plotted_any = True

        _style_time_axis(
            ax,
            dataset,
            logxscale=loglog,
            logyscale=loglog or logyscale,
        )
        if not panel_plotted:
            ax.set_visible(False)

    if not plotted_any:
        plt.close(fig)
        return

    fig.supxlabel("# queries processed", fontsize=14, y=0.045)
    _add_top_time_label(axes)
    _add_time_legend(fig, legend_entries)
    fig.tight_layout(rect=(0.055, 0.065, 1.0, 0.88), w_pad=0.25)
    dataset_prefix = (
        f"{TABLE1_DATASET_LABELS[configs[0][0]]}_" if len(configs) == 1 else ""
    )
    out = FIG_DIR / (
        f"{dataset_prefix}time_vs_numcf_estim{DEFAULT_N_ESTIMATORS}"
        f"__depth{DEFAULT_MAX_DEPTH}__build{int(include_build_time)}.pdf"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_total_time1000_vs_estimators(
    df_cfg: pd.DataFrame,
    df_points: pd.DataFrame,
    fixed_max_depth: int | None = DEFAULT_MAX_DEPTH,
    k: int = N_SAMPLES,
    include_build_time: bool = True,
    add_std: bool = False,
    add_ste: bool = False,
    std_alpha: float = 0.15,
    logyscale: bool = False,
    fixed_seed: int | None = None,
) -> None:
    df_use = df_cfg.copy()
    if fixed_max_depth is not None:
        df_use = df_use[df_use["max_depth"] == int(fixed_max_depth)]
        if fixed_seed is not None:
            df_use = df_use[df_use["seed"] == int(fixed_seed)]
    if df_use.empty:
        return

    configs: list[tuple[str, pd.DataFrame]] = []
    for dataset in TABLE1_DATASET_ORDER:
        sub_ds_cfg = df_use[df_use["dataset"] == dataset]
        if sub_ds_cfg.empty:
            continue
        configs.append((dataset, sub_ds_cfg))

    if not configs:
        return

    fig, axes = _time_panel_figure(len(configs))
    legend_entries: dict[str, Any] = {}
    plotted_any = False

    for ax, (dataset, sub_ds_cfg) in zip(axes, configs):
        panel_plotted = False
        for method in SCALABILITY_METHODS:
            xs: list[int] = []
            mus: list[float] = []
            mins: list[float] = []
            maxs: list[float] = []
            ses: list[float] = []
            for n_estimators in sorted(sub_ds_cfg["n_estimators"].dropna().unique()):
                sub_cfg, sub_pts = _config_slice(
                    df_cfg, df_points, dataset, int(n_estimators), int(fixed_max_depth)
                )
                if sub_pts.empty:
                    continue
                values = total_time_k_values_for_method(
                    sub_cfg,
                    sub_pts,
                    method,
                    k=k,
                    include_build_time=include_build_time,
                )
                if not values:
                    continue
                mu, sd = mean_std(values)
                if not np.isfinite(mu):
                    continue
                xs.append(int(n_estimators))
                mus.append(mu)
                mins.append(float(np.min(values)))
                maxs.append(float(np.max(values)))
                assert 0.0 <= sd or np.isfinite(sd), (
                    f"SD should be non-negative or NaN, got {sd}"
                )
                ses.append(0.0 if not np.isfinite(sd) else sd / np.sqrt(len(values)))

            if not xs:
                continue
            xs_arr = np.asarray(xs, dtype=np.int64)
            mu_arr = np.asarray(mus, dtype=np.float64)
            min_arr = np.asarray(mins, dtype=np.float64)
            max_arr = np.asarray(maxs, dtype=np.float64)
            se_arr = np.asarray(ses, dtype=np.float64)
            line = _plot_time_series(ax, xs_arr, mu_arr, method, marker="o")
            legend_entries.setdefault(_method_label(method), line)
            if add_std:
                low = min_arr
                high = max_arr
                fill_mask = np.isfinite(low) & np.isfinite(high)
                if logyscale:
                    fill_mask &= (low > 0.0) & (high > 0.0)
                ax.fill_between(
                    xs_arr[fill_mask],
                    low[fill_mask],
                    high[fill_mask],
                    color=line.get_color(),
                    alpha=std_alpha,
                    linewidth=0.0,
                    zorder=2,
                )
            if add_ste:
                low = mu_arr - se_arr
                high = mu_arr + se_arr
                fill_mask = np.isfinite(low) & np.isfinite(high)
                if logyscale:
                    fill_mask &= (low > 0.0) & (high > 0.0)
                ax.fill_between(
                    xs_arr[fill_mask],
                    low[fill_mask],
                    high[fill_mask],
                    color=line.get_color(),
                    alpha=std_alpha,
                    linewidth=0.0,
                    zorder=2,
                )
            panel_plotted = True
            plotted_any = True

        _style_time_axis(ax, dataset, logyscale=logyscale)
        if not panel_plotted:
            ax.set_visible(False)

    if not plotted_any:
        plt.close(fig)
        return

    fig.supxlabel("#Trees", fontsize=14, y=0.045)
    _add_top_time_label(axes)
    _add_time_legend(fig, legend_entries)
    fig.tight_layout(rect=(0.055, 0.065, 1.0, 0.88), w_pad=0.25)
    depth_tag = (
        f"__depth{int(fixed_max_depth)}"
        if fixed_max_depth is not None
        else "__depthALL"
    )
    std_tag = "__std1" if add_std else "__std0"
    dataset_tag = (
        f"_{TABLE1_DATASET_LABELS[configs[0][0]]}" if len(configs) == 1 else ""
    )
    out = FIG_DIR / f"time_vs_estimators{dataset_tag}{depth_tag}{std_tag}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_total_time1000_vs_depth_fixed_estimators(
    df_cfg: pd.DataFrame,
    df_points: pd.DataFrame,
    fixed_n_estimators: int | None = DEFAULT_N_ESTIMATORS,
    k: int = N_SAMPLES,
    include_build_time: bool = True,
    add_std: bool = False,
    add_ste: bool = False,
    std_alpha: float = 0.15,
    logyscale: bool = False,
    fixed_seed: int | None = None,
) -> None:
    df_use = df_cfg.copy()
    if fixed_n_estimators is not None:
        df_use = df_use[df_use["n_estimators"] == int(fixed_n_estimators)]
        if fixed_seed is not None:
            df_use = df_use[df_use["seed"] == int(fixed_seed)]
    if df_use.empty:
        return

    configs: list[tuple[str, pd.DataFrame]] = []
    for dataset in TABLE1_DATASET_ORDER:
        sub_ds_cfg = df_use[df_use["dataset"] == dataset]
        if sub_ds_cfg.empty:
            print(f"No configurations found for dataset {dataset}")
            continue
        configs.append((dataset, sub_ds_cfg))

    if not configs:
        return

    fig, axes = _time_panel_figure(len(configs))
    legend_entries: dict[str, Any] = {}
    plotted_any = False

    for ax, (dataset, sub_ds_cfg) in zip(axes, configs):
        panel_plotted = False
        for method in SCALABILITY_METHODS:
            xs: list[int] = []
            mus: list[float] = []
            mins: list[float] = []
            maxs: list[float] = []
            ses: list[float] = []
            for max_depth in sorted(sub_ds_cfg["max_depth"].dropna().unique()):
                sub_cfg, sub_pts = _config_slice(
                    df_cfg, df_points, dataset, int(fixed_n_estimators), int(max_depth)
                )
                if sub_pts.empty:
                    continue
                values = total_time_k_values_for_method(
                    sub_cfg,
                    sub_pts,
                    method,
                    k=k,
                    include_build_time=include_build_time,
                )
                if not values:
                    continue
                mu, sd = mean_std(values)
                if not np.isfinite(mu):
                    continue
                xs.append(int(max_depth))
                mus.append(mu)
                mins.append(float(np.min(values)))
                maxs.append(float(np.max(values)))
                ses.append(0.0 if not np.isfinite(sd) else sd / np.sqrt(len(values)))

            if not xs:
                continue
            xs_arr = np.asarray(xs, dtype=np.int64)
            mu_arr = np.asarray(mus, dtype=np.float64)
            min_arr = np.asarray(mins, dtype=np.float64)
            max_arr = np.asarray(maxs, dtype=np.float64)
            se_arr = np.asarray(ses, dtype=np.float64)
            line = _plot_time_series(ax, xs_arr, mu_arr, method, marker="o")
            legend_entries.setdefault(_method_label(method), line)
            if add_std:
                low = min_arr
                high = max_arr
                fill_mask = np.isfinite(low) & np.isfinite(high)
                if logyscale:
                    fill_mask &= (low > 0.0) & (high > 0.0)
                ax.fill_between(
                    xs_arr[fill_mask],
                    low[fill_mask],
                    high[fill_mask],
                    color=line.get_color(),
                    alpha=std_alpha,
                    linewidth=0.0,
                    zorder=2,
                )
            if add_ste:
                low = mu_arr - se_arr
                high = mu_arr + se_arr
                fill_mask = np.isfinite(low) & np.isfinite(high)
                if logyscale:
                    fill_mask &= (low > 0.0) & (high > 0.0)
                ax.fill_between(
                    xs_arr[fill_mask],
                    low[fill_mask],
                    high[fill_mask],
                    color=line.get_color(),
                    alpha=std_alpha,
                    linewidth=0.0,
                    zorder=2,
                )

            panel_plotted = True
            plotted_any = True

        _style_time_axis(ax, dataset, logyscale=logyscale)
        if not panel_plotted:
            ax.set_visible(False)

    if not plotted_any:
        plt.close(fig)
        return

    fig.supxlabel("Depth", fontsize=14, y=0.045)
    _add_top_time_label(axes)
    _add_time_legend(fig, legend_entries)
    fig.tight_layout(rect=(0.055, 0.065, 1.0, 0.88), w_pad=0.25)
    estim_tag = (
        f"__estim{int(fixed_n_estimators)}"
        if fixed_n_estimators is not None
        else "__estimALL"
    )
    std_tag = "__std1" if add_std else "__std0"
    dataset_tag = (
        f"_{TABLE1_DATASET_LABELS[configs[0][0]]}" if len(configs) == 1 else ""
    )
    out = FIG_DIR / f"time_vs_depth{dataset_tag}{estim_tag}{std_tag}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def make_table1_latex(
    df_cfg: pd.DataFrame,
    df_points: pd.DataFrame,
    *,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    max_depth: int = DEFAULT_MAX_DEPTH,
    methods: tuple[str, ...] = METHOD_ORDER,
    error_metric: str | None = None,
) -> str:
    if error_metric is not None:
        _validate_table1_error_metric(error_metric)
    metric_layouts = {method: _table_metrics_for_method(method) for method in methods}
    column_count = sum(len(metric_layouts[method]) for method in methods)
    lines: list[str] = []
    lines.append(r"\begin{tabular}{l" + "r" * column_count + "}")
    lines.append(r"\toprule")
    header = ["Dataset"] + [
        rf"\multicolumn{{{len(metric_layouts[method])}}}{{c}}{{{_method_label(method)}}}"
        for method in methods
    ]
    lines.append(" & ".join(header) + r" \\")

    start_col = 2
    cmidrules: list[str] = []
    for method in methods:
        end_col = start_col + len(metric_layouts[method]) - 1
        cmidrules.append(rf"\cmidrule(lr){{{start_col}-{end_col}}}")
        start_col = end_col + 1
    lines.append("".join(cmidrules))
    lines.append(
        " & ".join(
            [""]
            + [
                " & ".join(
                    _table_metric_label(metric) for metric in metric_layouts[method]
                )
                for method in methods
            ]
        )
        + r" \\"
    )
    lines.append(r"\midrule")

    for dataset in TABLE1_DATASET_ORDER:
        sub_cfg, sub_pts = _config_slice(
            df_cfg, df_points, dataset, n_estimators, max_depth
        )
        if sub_cfg.empty or sub_pts.empty:
            continue

        row_vals = [TABLE1_DATASET_LABELS.get(dataset, dataset)]
        for method in methods:
            build_mu, _ = _build_time_mu_sd(sub_cfg, method)
            t1000, _ = total_time_k_mu_sd_for_method(
                sub_cfg, sub_pts, method, k=N_SAMPLES, include_build_time=False
            )
            fail_pct = _failure_pct(sub_pts, method)
            distance_ratio = _table_distance_ratio_vs_optimal(sub_pts, method)
            metric_values = {
                "t0": build_mu,
                "t1000": t1000,
                "fail_pct": fail_pct,
                "distance_ratio": distance_ratio,
            }
            row_vals.extend(
                _fmt_table_value(metric_values[metric])
                for metric in metric_layouts[method]
            )

        lines.append(" & ".join(row_vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--table1-error-metric",
        choices=TABLE1_ERROR_METRICS,
        default=None,
        help=(
            "Deprecated compatibility option. Table 1 now reports D, the summed "
            "valid CF cost divided by the summed optimal cost."
        ),
    )
    return parser.parse_args()


def main(table1_error_metric: str | None = None) -> None:
    if table1_error_metric is not None:
        _validate_table1_error_metric(table1_error_metric)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    set_pub_style()
    print("Loading results...")
    df_cfg, df_points = build_raw_result_frames(RESULTS_ROOT, paper_slices=True)
    if df_cfg.empty or df_points.empty:
        raise RuntimeError(f"No performances_*.json files found under {RESULTS_ROOT}")
    print("Making Table 1...")
    table1_tex = make_table1_latex(
        df_cfg,
        df_points,
        n_estimators=DEFAULT_N_ESTIMATORS,
        max_depth=DEFAULT_MAX_DEPTH,
        error_metric=table1_error_metric,
    )
    table1_path = TABLE_DIR / (
        f"table1_depth{DEFAULT_MAX_DEPTH}_estim{DEFAULT_N_ESTIMATORS}.tex"
    )
    table1_path.write_text(table1_tex, encoding="utf-8")
    print(table1_tex)
    print(f"Wrote {table1_path}")

    plot_time_figures(df_cfg, df_points)


def plot_time_figures(df_cfg: pd.DataFrame, df_points: pd.DataFrame) -> None:
    print("Plotting cumulative time vs number of CFs...")
    plot_cumtime_vs_numcf(
        df_cfg, df_points, include_build_time=True, loglog=True, add_std=True
    )
    plot_cumtime_vs_numcf(
        df_cfg, df_points, include_build_time=False, loglog=True, add_std=True
    )
    print("Plotting total time vs number of estimators...")
    plot_total_time1000_vs_estimators(
        df_cfg,
        df_points,
        fixed_max_depth=DEFAULT_MAX_DEPTH,
        include_build_time=True,
        add_std=True,
        logyscale=True,
    )
    print("Plotting total time vs depth...")
    plot_total_time1000_vs_depth_fixed_estimators(
        df_cfg,
        df_points,
        fixed_n_estimators=DEFAULT_N_ESTIMATORS,
        include_build_time=True,
        add_std=True,
        logyscale=True,
    )


if __name__ == "__main__":
    args = _parse_args()
    main(table1_error_metric=args.table1_error_metric)
