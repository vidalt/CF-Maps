from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathlib import Path
from typing import Dict, List, Union

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Rectangle

from experiments.helpers import read_json
from experiments.parameters import (
    ALPHAS,
    DEFAULT_LEARNER,
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    FIGURES_DIR,
    MULTINORMS_DIR,
    NORMS,
)
from experiments.parameters import boxplot_datasets as DATASETS


def collect_query_times(
    multinorms_dir: Union[str, Path] = MULTINORMS_DIR,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    max_depth: int = 5,
    learner: str = DEFAULT_LEARNER,
    datasets: List[str] = DATASETS,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Returns:
      times_by_dataset[dataset][norm_tag] = per-query times pooled across seeds/files
    """
    root = Path(multinorms_dir)
    out: Dict[str, Dict[str, List[float]]] = {
        ds: {str(n): [] for n in NORMS} for ds in datasets
    }


    for ds in datasets:
        ds_dir = root / ds
        if not ds_dir.exists():
            continue

        pattern = f"multinorm_{ds}_estimators{n_estimators}_depth{max_depth}_seed*_learner{learner}.json"
        for p in sorted(ds_dir.glob(pattern)):
            payload = read_json(p)

            # Safety checks
            if payload.get("n_estimators") != n_estimators:
                continue
            if payload.get("max_depth") != max_depth:
                continue
            if payload.get("learner") != learner:
                continue

            results_by_norm = payload.get("results_by_norm", {})
            for n in NORMS:
                tag = str(n)
                times = (results_by_norm.get(tag, {}) or {}).get("times", [])  # type: ignore
                if isinstance(times, list) and times:
                    out[ds][tag].extend(float(t) for t in times)  # type: ignore

    return out


def plot_grouped_boxplot(
    times_by_dataset: Dict[str, Dict[str, List[float]]],
    title: str,
    save_path: Union[str, Path] = "boxplot_times_by_dataset.pdf",
) -> None:
    datasets = [ds for ds in DATASETS if ds in times_by_dataset]
    norm_tags = [str(n) for n in NORMS]

    base_positions = list(range(len(datasets)))
    offsets = [-0.25, 0.0, 0.25]  # norms 1,2,inf
    width = 0.22

    fig, ax = plt.subplots(figsize=(8, 6))

    for j, tag in enumerate(norm_tags):
        data = [times_by_dataset[ds][tag] for ds in datasets]
        positions = [i + offsets[j] for i in base_positions]

        bp = ax.boxplot(
            data,
            positions=positions,
            widths=width,
            patch_artist=True,
            showfliers=True,
            manage_ticks=False,
        )

        for box in bp["boxes"]:
            box.set_facecolor("gray")
            box.set_alpha(ALPHAS[tag])
            box.set_edgecolor("gray")
        for k in ["whiskers", "caps", "medians"]:
            for item in bp[k]:
                item.set_color("gray")

    ax.set_xticks(base_positions)
    ax.set_xticklabels(["BC", "CP", "FI", "PD", "SE"], ha="right", fontsize=16)
    ax.set_ylabel("Time (s)", fontsize=16)
    legend_items = [TextArea("Objective:", textprops=dict(size=16))]

    pretty_labels = [r"$L_1$", r"$L_2$", r"$L_\infty$"]
    for tag, lab in zip(norm_tags, pretty_labels):
        da = DrawingArea(16, 10, 0, 0)  # taille du petit carré
        rect = Rectangle(
            (0, 0), 16, 10, facecolor="gray", edgecolor="gray", alpha=ALPHAS[tag]
        )
        da.add_artist(rect)

        legend_items.append(da)  # type: ignore
        legend_items.append(TextArea(f" {lab}  ", textprops=dict(size=16)))

    hbox = HPacker(children=legend_items, align="center", pad=0, sep=4)  # type: ignore

    anchored = AnchoredOffsetbox(
        loc="upper left",
        child=hbox,
        frameon=False,
        bbox_to_anchor=(0.3, 0.97),  # position (x,y) en coords axes
        bbox_transform=ax.transAxes,
        borderpad=0.0,
        pad=0.2,
    )
    ax.add_artist(anchored)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.yticks(fontsize=16)
    # plt.yscale("log")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    # plt.show()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    n_estimators = DEFAULT_N_ESTIMATORS
    max_depth = DEFAULT_MAX_DEPTH
    learner = DEFAULT_LEARNER

    times = collect_query_times(
        multinorms_dir=MULTINORMS_DIR,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learner=learner,
        datasets=DATASETS,
    )

    plot_grouped_boxplot(
        times_by_dataset=times,
        title=f"Query time per point — est={n_estimators}, depth={max_depth}, learner={learner}",
        save_path=FIGURES_DIR
        / f"boxplot_query_times_est{n_estimators}_depth{max_depth}_{learner}.pdf",
    )
