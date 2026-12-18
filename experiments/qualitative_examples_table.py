from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.parameters import BA_DATASETS_DIR as DATASETS_ROOT
from experiments.parameters import DATASET_LABELS, IMPLICIT_VALID_METHODS, encoded_features
from experiments.parameters import (
    QUALITATIVE_MAX_DEPTH as MAX_DEPTH,
)
from experiments.parameters import (
    QUALITATIVE_METHODS as METHODS,
)
from experiments.parameters import (
    QUALITATIVE_N_ESTIMATORS as N_ESTIMATORS,
)
from experiments.parameters import (
    QUALITATIVE_SAMPLE_COUNT as DEFAULT_SAMPLE_COUNT,
)
from experiments.parameters import (
    QUALITATIVE_SAMPLES as DEFAULT_DATASET_SAMPLES,
)
from experiments.parameters import (
    QUALITATIVE_SEED as SEED,
)
from experiments.parameters import RESULTS_DIR as DEFAULT_RESULTS_ROOT
from experiments.parameters import TABLES_DIR as DEFAULT_OUTPUT_ROOT

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


@dataclass(frozen=True)
class MethodResult:
    cf: list[float] | None
    valid: bool
    cost: float
    status: str = "ok"


@dataclass(frozen=True)
class ExampleResult:
    dataset: str
    sample_index: int
    source_label: int
    target_label: int
    query: list[float]
    methods: dict[str, MethodResult]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate qualitative tables directly from saved performances_*.json files."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=list(DEFAULT_DATASET_SAMPLES),
        help="Datasets to include. Defaults to those listed in DEFAULT_DATASET_SAMPLES.",
    )
    parser.add_argument(
        "--format",
        choices=("latex", "markdown"),
        default="latex",
        help="Output format. Defaults to latex.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output file path. Defaults to "
            "experiments/results/paper/tables/qualitative_examples.tex."
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Directory containing performances_*.json files.",
    )
    return parser.parse_args()


def resolve_path(path: Path, original_cwd: Path) -> Path:
    return path if path.is_absolute() else (original_cwd / path)


def resolve_output_path(args: argparse.Namespace, original_cwd: Path) -> Path:
    if args.output is not None:
        return resolve_path(args.output, original_cwd)
    filename = (
        "qualitative_examples.tex"
        if args.format == "latex"
        else "qualitative_examples.md"
    )
    return DEFAULT_OUTPUT_ROOT / filename


def resolve_dataset_samples(args: argparse.Namespace) -> dict[str, list[int]]:
    dataset_samples: dict[str, list[int]] = {}
    for dataset in args.datasets:
        samples = DEFAULT_DATASET_SAMPLES.get(dataset)
        dataset_samples[dataset] = (
            list(samples)
            if samples is not None
            else list(range(1, DEFAULT_SAMPLE_COUNT + 1))
        )
    return dataset_samples


def load_headers(dataset: str) -> list[str]:
    suffix = ".fixed.full.csv" if dataset in encoded_features else ".full.csv"
    dataset_path = DATASETS_ROOT / dataset / f"{dataset}{suffix}"
    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)

    if header[-1].lower() in {"target", "class"}:
        header = header[:-1]
    return header


def safe_float(value: Any) -> float:
    try:
        if value is None:
            return math.inf
        return float(value)
    except (TypeError, ValueError):
        return math.inf


def to_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        return [float(item) for item in value]
    except TypeError:
        return None


def format_number(value: float) -> str:
    if math.isclose(value, 0.0, abs_tol=1e-9):
        value = 0.0
    rounded = round(value)
    if math.isclose(value, rounded, abs_tol=1e-9):
        return str(int(rounded))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def load_performance_payload(
    dataset: str,
    results_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    perf_path = (
        results_root
        / f"performances_{dataset}_estimators{N_ESTIMATORS}_depth{MAX_DEPTH}_seed{SEED}.json"
    )
    payload = json.loads(perf_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise ValueError(f"Unexpected performances JSON structure: {perf_path}")
    global_row = dict(payload[0])  # type: ignore[assignment]
    point_rows = [entry if isinstance(entry, dict) else {} for entry in payload[1:]]  # type: ignore[list-item]
    return global_row, point_rows, perf_path  # type: ignore[return]


def simplify_status(error: Any) -> str:
    if error in {None, ""}:
        return "missing"
    error_text = str(error).strip().lower()
    if "timed out" in error_text or "timeout" in error_text:
        return "timed_out"
    return "error"


def parse_method_result(
    method_key: str,
    row: dict[str, Any],
    selected_methods: set[str],
) -> MethodResult:
    method_fields_present = any(
        f"{method_key}_{suffix}" in row for suffix in ("cf", "cost", "valid", "error")
    )
    if method_key not in selected_methods and not method_fields_present:
        return MethodResult(cf=None, valid=False, cost=math.inf, status="not_run")

    cf = to_float_list(row.get(f"{method_key}_cf"))
    if method_key in IMPLICIT_VALID_METHODS:
        valid = cf is not None
    else:
        valid = bool(row.get(f"{method_key}_valid")) and cf is not None
    cost = safe_float(row.get(f"{method_key}_cost"))
    status = "ok" if cf is not None else simplify_status(row.get(f"{method_key}_error"))
    return MethodResult(cf=cf, valid=valid, cost=cost, status=status)


def require_label(
    row: dict[str, Any],
    key: str,
    *,
    dataset: str,
    sample_index: int,
    perf_path: Path,
) -> int:
    if key not in row:
        raise ValueError(
            f"{perf_path.name} row {sample_index} for {dataset} is missing '{key}'."
        )
    try:
        return int(row[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{perf_path.name} row {sample_index} for {dataset} has an invalid '{key}'."
        ) from exc


def build_example_from_row(
    dataset: str,
    sample_index: int,
    row: dict[str, Any],
    *,
    perf_path: Path,
    selected_methods: set[str],
) -> ExampleResult:
    query = to_float_list(row.get("query"))
    if query is None:
        raise ValueError(
            f"{perf_path.name} row {sample_index} for {dataset} is missing 'query'."
        )

    source_label = require_label(
        row,
        "query_label",
        dataset=dataset,
        sample_index=sample_index,
        perf_path=perf_path,
    )
    target_label = require_label(
        row,
        "target_label",
        dataset=dataset,
        sample_index=sample_index,
        perf_path=perf_path,
    )

    methods = {
        method_key: parse_method_result(method_key, row, selected_methods)
        for method_key, _ in METHODS
    }
    return ExampleResult(
        dataset=dataset,
        sample_index=sample_index,
        source_label=source_label,
        target_label=target_label,
        query=query,
        methods=methods,
    )


def validate_feature_lengths(
    dataset: str,
    sample_index: int,
    headers: list[str],
    example: ExampleResult,
    *,
    perf_path: Path,
) -> None:
    expected_features = len(headers)
    if len(example.query) != expected_features:
        raise ValueError(
            f"{perf_path.name} row {sample_index} for {dataset} has "
            f"{len(example.query)} query features, expected {expected_features}."
        )
    for method_key, _ in METHODS:
        cf = example.methods[method_key].cf
        if cf is not None and len(cf) != expected_features:
            raise ValueError(
                f"{perf_path.name} row {sample_index} for {dataset} has {len(cf)} "
                f"features for {method_key}_cf, expected {expected_features}."
            )


def load_dataset_examples(
    dataset: str,
    sample_indices: list[int],
    results_root: Path,
) -> tuple[list[str], list[ExampleResult]]:
    headers = load_headers(dataset)
    global_row, point_rows, perf_path = load_performance_payload(dataset, results_root)
    selected_methods = {
        str(method)
        for method in global_row.get("selected_methods", [])
        if isinstance(method, str)
    }

    examples: list[ExampleResult] = []
    for sample_index in sample_indices:
        if sample_index < 1 or sample_index > len(point_rows):
            raise IndexError(
                f"{perf_path.name} does not contain sample #{sample_index}; "
                f"available rows: 1-{len(point_rows)}."
            )
        example = build_example_from_row(
            dataset,
            sample_index,
            point_rows[sample_index - 1],
            perf_path=perf_path,
            selected_methods=selected_methods,
        )
        validate_feature_lengths(
            dataset,
            sample_index,
            headers,
            example,
            perf_path=perf_path,
        )
        examples.append(example)
    return headers, examples


def row_label(method_label: str, result: MethodResult) -> str:
    if result.cf is None:
        return f"{method_label} [{result.status.lower()}]"
    if not result.valid:
        return f"{method_label} [invalid]"
    return method_label


def row_values(values: list[float] | None, n_features: int) -> list[str]:
    if values is None:
        return ["--"] * n_features
    return [format_number(value) for value in values]


def format_cost(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    return format_number(value)


def sample_header_label(example: ExampleResult) -> str:
    return (
        f"Sample #{example.sample_index} "
        f"({example.source_label}->{example.target_label})"
    )


def escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def render_markdown(
    dataset_headers: dict[str, list[str]],
    dataset_examples: dict[str, list[ExampleResult]],
) -> str:
    lines = [
        (
            f"<!-- Generated from performances_*.json with n_estimators={N_ESTIMATORS}, "
            f"max_depth={MAX_DEPTH}, seed={SEED}. -->"
        ),
        "",
    ]

    for dataset, examples in dataset_examples.items():
        headers = dataset_headers[dataset]
        lines.append(f"## {DATASET_LABELS.get(dataset, dataset)}")
        lines.append("| Row | " + " | ".join(headers) + " | L1 cost |")
        lines.append("|---|" + "---|" * len(headers) + "---|")

        for example in examples:
            sample_label = sample_header_label(example)
            lines.append(
                "| " + " | ".join([sample_label, *([""] * (len(headers) + 1))]) + " |"
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        "Query",
                        *row_values(example.query, len(headers)),
                        format_cost(0.0),
                    ]
                )
                + " |"
            )
            for method_key, method_name in METHODS:
                result = example.methods[method_key]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            row_label(method_name, result),
                            *row_values(result.cf, len(headers)),
                            format_cost(result.cost),
                        ]
                    )
                    + " |"
                )
        lines.append("")

    return "\n".join(lines) + "\n"


def render_latex(
    dataset_headers: dict[str, list[str]],
    dataset_examples: dict[str, list[ExampleResult]],
) -> str:
    lines = [
        r"% Requires \usepackage{booktabs}",
        (
            "% Generated by experiments/qualitative_examples_table.py "
            f"from performances_*.json with n_estimators={N_ESTIMATORS}, "
            f"max_depth={MAX_DEPTH}, seed={SEED}."
        ),
        "",
    ]

    for dataset, examples in dataset_examples.items():
        headers = dataset_headers[dataset]
        colspec = "l" + "r" * len(headers) + "r"
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(
            rf"\caption{{{escape_latex(DATASET_LABELS.get(dataset, dataset))} qualitative examples}}"
        )
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{" + colspec + "}")
        lines.append(r"\toprule")
        lines.append(
            "Row & "
            + " & ".join(escape_latex(h) for h in headers)
            + r" & $L_1$ cost \\"
        )
        lines.append(r"\midrule")

        for example_index, example in enumerate(examples):
            sample_label = escape_latex(sample_header_label(example))
            lines.append(
                rf"\multicolumn{{{len(headers) + 2}}}{{l}}{{{sample_label}}} \\"
            )
            query_row = [
                "Query",
                *row_values(example.query, len(headers)),
                format_cost(0.0),
            ]
            lines.append(" & ".join(query_row) + r" \\")
            for method_key, method_name in METHODS:
                result = example.methods[method_key]
                method_row = [
                    escape_latex(row_label(method_name, result)),
                    *row_values(result.cf, len(headers)),
                    format_cost(result.cost),
                ]
                lines.append(" & ".join(method_row) + r" \\")
            if example_index != len(examples) - 1:
                lines.append(r"\midrule")

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}%")
        lines.append(r"}")
        lines.append(r"\end{table}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    original_cwd = Path.cwd()
    args = parse_args()
    output_path = resolve_output_path(args, original_cwd)
    results_root = resolve_path(args.results_root, original_cwd)
    dataset_samples = resolve_dataset_samples(args)

    dataset_headers: dict[str, list[str]] = {}
    dataset_examples: dict[str, list[ExampleResult]] = {}

    for dataset, sample_indices in dataset_samples.items():
        headers, examples = load_dataset_examples(dataset, sample_indices, results_root)
        dataset_headers[dataset] = headers
        dataset_examples[dataset] = examples

    if args.format == "latex":
        rendered = render_latex(dataset_headers, dataset_examples)
    else:
        rendered = render_markdown(dataset_headers, dataset_examples)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote qualitative tables to {output_path}")


if __name__ == "__main__":
    main()
