from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import heapq
import itertools
import os
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cfmaps import CFMapsGenerator
from cfmaps.models.KDTree import LpKdTree
from cfmaps.utils._BAWrapper import BornAgainTree
from cfmaps.utils._rectangles import HRectangle
from experiments.helpers import (
    get_ba_tree_path,
    get_feature_bounds_from_dataset,
    get_feature_data,
    get_hyper_rectangles_from_ba_tree,
    load_dataset,
    parse_ba_tree_file,
    parse_onehot_groups,
)
from experiments.parameters import (
    BA_DATASETS_DIR,
    DATASET_LABELS,
    DATASETS,
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    SEEDS,
    boxplot_datasets,
    encoded_features,
)
from experiments.parameters import (
    KDTREE_TABLE_NORMS as NORMS,
)
from experiments.parameters import (
    NORM_LABELS as NORM_LABELS,
)

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))


DATASET_ORDER = DATASETS


@dataclass(frozen=True)
class SeedMetrics:
    nodes: int
    memory_bytes: int
    mean_visited_nodes_per_query: float


@dataclass(frozen=True)
class SummaryMetrics:
    mean_nodes: float
    std_nodes: float
    mean_memory_bytes: float
    std_memory_bytes: float
    mean_visited_nodes_per_query: float
    std_visited_nodes_per_query: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the CF-Maps KD-tree ensemble for the five paper datasets at fixed "
            "n_estimators/max_depth and print the averaged node-count/memory/"
            "visited-nodes table."
        )
    )
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument(
        "--memory-unit",
        choices=("bytes", "KiB", "MiB"),
        default="KiB",
        help="Unit used in the rendered memory columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path. If omitted, the table is only printed to stdout.",
    )
    return parser.parse_args()


def build_cfmap(
    dataset_name: str,
    n_estimators: int,
    max_depth: int,
    seed: int,
) -> tuple[
    CFMapsGenerator,
    BornAgainTree,
    np.ndarray[Any, np.dtype[np.float64]],
]:
    X_train, _, X_test, _ = load_dataset(
        dataset_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    typed_csv_path = BA_DATASETS_DIR / dataset_name / f"{dataset_name}.csv"
    feature_types, feature_possible_values = get_feature_data(X_train, typed_csv_path)

    ba_tree_path = get_ba_tree_path(
        dataset_name=dataset_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    if not ba_tree_path.exists():
        raise FileNotFoundError(
            f"Missing extraction file: {ba_tree_path}. Run experiments.BAExperiments "
            "for this dataset, tree count, depth, and seed before building the KD-tree table."
        )
    ba_tree = parse_ba_tree_file(ba_tree_path)
    feature_mins, feature_maxs = get_feature_bounds_from_dataset(X_train)
    rectangles = get_hyper_rectangles_from_ba_tree(ba_tree, feature_mins, feature_maxs)
    bounds = [
        (float(feature_mins[i]), float(feature_maxs[i]))
        for i in range(X_train.shape[1])
    ]

    return (
        CFMapsGenerator(
            rectangles=rectangles,
            norm=1,
            bounds=bounds,
            feature_types=feature_types,
            feature_possible_values=feature_possible_values,
            data=X_train,
            onehot_groups=parse_onehot_groups(encoded_features.get(dataset_name)),
        ),
        ba_tree,
        X_test,
    )


def count_tree_nodes(node: LpKdTree.Node | None) -> int:
    if node is None:
        return 0
    return 1 + count_tree_nodes(node.left) + count_tree_nodes(node.right)


def count_kdtree_ensemble_nodes(cf: CFMapsGenerator) -> int:
    total = 0
    for generator in cf.generators:
        tree = getattr(generator, "tree", None)
        if tree is None:
            raise ValueError("KD-tree generator was not built correctly.")
        total += count_tree_nodes(tree.root)
    return total


def count_visited_nodes_for_query(
    tree: LpKdTree,
    x: np.ndarray[Any, np.dtype[np.float64]],
) -> int:
    best_dist = float("inf")
    visited_nodes = 0

    counter = itertools.count()
    heap: list[tuple[float, int, LpKdTree.Node]] = []

    d0 = tree._mindist(x, tree.root.lb, tree.root.ub)  # type: ignore
    heapq.heappush(heap, (d0, next(counter), tree.root))

    while heap:
        d_lb, _, node = heapq.heappop(heap)
        if d_lb >= best_dist:
            break

        visited_nodes += 1

        if node.rects is not None:
            for rect in node.rects:
                d_exact = tree._rect_dist(x, rect)  # type: ignore
                if d_exact < best_dist:
                    best_dist = d_exact
            continue

        if node.left is None or node.right is None:
            raise ValueError("KD-tree internal node is missing a child.")

        dl = tree._mindist(x, node.left.lb, node.left.ub)  # type: ignore
        if dl < best_dist:
            heapq.heappush(heap, (dl, next(counter), node.left))

        dr = tree._mindist(x, node.right.lb, node.right.ub)  # type: ignore
        if dr < best_dist:
            heapq.heappush(heap, (dr, next(counter), node.right))

    return visited_nodes


def mean_visited_nodes_per_query(
    cf: CFMapsGenerator,
    query_points: np.ndarray[Any, np.dtype[np.float64]],
    desired_classes: np.ndarray[Any, np.dtype[np.int64]],
) -> float:
    if query_points.shape[0] != desired_classes.shape[0]:
        raise ValueError("Query points and desired classes must have the same length.")
    if query_points.shape[0] == 0:
        return 0.0

    total_visited_nodes = 0
    for x, desired_class in zip(query_points, desired_classes):
        generator = cf.generators[int(desired_class)]
        tree = getattr(generator, "tree", None)
        if tree is None:
            raise ValueError("KD-tree generator was not built correctly.")
        total_visited_nodes += count_visited_nodes_for_query(tree, x)  # type: ignore

    return total_visited_nodes / float(query_points.shape[0])


def deep_size(obj: Any, seen: set[int] | None = None) -> int:
    if seen is None:
        seen = set()
    total_size = 0
    stack: list[Any] = [obj]

    while stack:
        current = stack.pop()
        current_id = id(current)
        if current_id in seen:
            continue
        seen.add(current_id)

        total_size += sys.getsizeof(current)

        if isinstance(
            current,
            (str, bytes, bytearray, memoryview, int, float, complex, bool, type(None)),
        ):
            continue

        if isinstance(current, np.ndarray):
            continue

        if isinstance(current, LpKdTree):
            stack.append(current.root)
            stack.append(current.encoded_features)
            stack.append(current.rectangles)
            continue

        if isinstance(current, LpKdTree.Node):
            stack.append(current.lb)
            stack.append(current.ub)
            stack.append(current.left)
            stack.append(current.right)
            stack.append(current.rects)
            stack.append(current.split_dim)
            stack.append(current.split_val)
            continue

        if isinstance(current, HRectangle):
            stack.append(current.lb)
            stack.append(current.ub)
            stack.append(current.name)
            stack.append(current.class_label)
            stack.append(current.leaf_id)
            continue

        if isinstance(current, dict):
            stack.extend(current.keys())  # type: ignore
            stack.extend(current.values())  # type: ignore
            continue

        if isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)  # type: ignore
            continue

        if hasattr(current, "__dict__"):
            stack.append(vars(current))
            continue

        if hasattr(current, "__slots__"):
            for slot in current.__slots__:
                if hasattr(current, slot):
                    stack.append(getattr(current, slot))

    return total_size


def measure_seed_metrics(
    dataset_name: str,
    n_estimators: int,
    max_depth: int,
    seed: int,
) -> dict[int | Literal["inf"], SeedMetrics]:
    cf, ba_tree, X_test = build_cfmap(
        dataset_name=dataset_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    current_labels = ba_tree.predict(X_test)
    desired_classes = ((current_labels + 1) % ba_tree.n_classes).astype(np.int64)
    out: dict[int | Literal["inf"], SeedMetrics] = {}

    for norm in NORMS:
        cf.norm = norm
        cf.train_kdtree()
        kdtree_objects = [
            getattr(generator, "tree", None) for generator in cf.generators
        ]
        if any(tree is None for tree in kdtree_objects):
            raise ValueError("At least one KD-tree is missing after train_kdtree().")

        out[norm] = SeedMetrics(
            nodes=count_kdtree_ensemble_nodes(cf),
            memory_bytes=deep_size(kdtree_objects),
            mean_visited_nodes_per_query=mean_visited_nodes_per_query(
                cf,
                X_test,
                desired_classes,
            ),
        )

    return out


def summarize(metrics: list[SeedMetrics]) -> SummaryMetrics:
    node_values = [metric.nodes for metric in metrics]
    memory_values = [metric.memory_bytes for metric in metrics]
    visited_values = [metric.mean_visited_nodes_per_query for metric in metrics]
    return SummaryMetrics(
        mean_nodes=statistics.mean(node_values),
        std_nodes=statistics.stdev(node_values) if len(node_values) > 1 else 0.0,
        mean_memory_bytes=statistics.mean(memory_values),
        std_memory_bytes=statistics.stdev(memory_values)
        if len(memory_values) > 1
        else 0.0,
        mean_visited_nodes_per_query=statistics.mean(visited_values),
        std_visited_nodes_per_query=statistics.stdev(visited_values)
        if len(visited_values) > 1
        else 0.0,
    )


def build_summary(
    n_estimators: int,
    max_depth: int,
) -> dict[str, dict[int | Literal["inf"], SummaryMetrics]]:
    summary: dict[str, dict[int | Literal["inf"], SummaryMetrics]] = {}
    for dataset_name in DATASET_ORDER:
        if dataset_name not in boxplot_datasets:
            continue
        print(
            f"[dataset={dataset_name}] n_estimators={n_estimators} max_depth={max_depth}",
            file=sys.stderr,
        )
        per_norm_seed_metrics: dict[int | Literal["inf"], list[SeedMetrics]] = {
            norm: [] for norm in NORMS
        }
        for seed in SEEDS:
            print(f"  [seed={seed}] building CF-Maps KD-trees", file=sys.stderr)
            seed_metrics = measure_seed_metrics(
                dataset_name=dataset_name,
                n_estimators=n_estimators,
                max_depth=max_depth,
                seed=seed,
            )
            for norm, metric in seed_metrics.items():
                per_norm_seed_metrics[norm].append(metric)

        summary[dataset_name] = {
            norm: summarize(metrics) for norm, metrics in per_norm_seed_metrics.items()
        }
    return summary


def convert_memory(value_bytes: float, unit: str) -> float:
    if unit == "bytes":
        return value_bytes
    if unit == "KiB":
        return value_bytes / 1024.0
    if unit == "MiB":
        return value_bytes / (1024.0**2)
    raise ValueError(f"Unsupported memory unit: {unit}")


def format_nodes(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.1f} $\\pm$ {std_value:.1f}"


def format_memory(mean_value: float, std_value: float, unit: str) -> str:
    mean_converted = convert_memory(mean_value, unit)
    std_converted = convert_memory(std_value, unit)
    decimals = 1 if unit == "bytes" else 2
    return f"{mean_converted:.{decimals}f} $\\pm$ {std_converted:.{decimals}f}"


def render_latex_table(
    summary: dict[str, dict[int | Literal["inf"], SummaryMetrics]],
    memory_unit: str,
) -> str:
    lines: list[str] = []
    lines.append(r"\begin{tabular}{l" + "r" * (3 * len(NORMS)) + "}")
    lines.append(r"\toprule")
    header = ["Dataset"]
    cmidrules: list[str] = []
    subheader = [""]
    for idx, norm in enumerate(NORMS):
        start_col = 2 + 3 * idx
        end_col = start_col + 2
        header.append(rf"\multicolumn{{3}}{{c}}{{{NORM_LABELS[norm]}}}")
        cmidrules.append(rf"\cmidrule(lr){{{start_col}-{end_col}}}")
        subheader.extend(["Nodes", rf"Memory [{memory_unit}]", "Visited/query"])
    lines.append(" & ".join(header) + r" \\")
    lines.append("".join(cmidrules))
    lines.append(" & ".join(subheader) + r" \\")
    lines.append(r"\midrule")

    for dataset_name in DATASET_ORDER:
        if dataset_name not in summary:
            continue
        row = [DATASET_LABELS[dataset_name]]
        for norm in NORMS:
            norm_summary = summary[dataset_name][norm]
            row.append(format_nodes(norm_summary.mean_nodes, norm_summary.std_nodes))
            row.append(
                format_memory(
                    norm_summary.mean_memory_bytes,
                    norm_summary.std_memory_bytes,
                    memory_unit,
                )
            )
            row.append(
                format_nodes(
                    norm_summary.mean_visited_nodes_per_query,
                    norm_summary.std_visited_nodes_per_query,
                )
            )
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    summary = build_summary(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    table = render_latex_table(summary, memory_unit=args.memory_unit)
    print(table)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table + "\n", encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
