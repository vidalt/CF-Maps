from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import experiments.qualitative_examples_table as qualitative_examples_table


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_dataset_csv(datasets_root: Path, dataset: str) -> None:
    dataset_path = datasets_root / dataset / f"{dataset}.full.csv"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text("f1,f2,target\n0,1,0\n", encoding="utf-8")


def test_load_dataset_examples_reads_saved_performances_rows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset = "Breast-Cancer-Wisconsin"
    datasets_root = tmp_path / "datasets"
    results_root = tmp_path / "results"

    _write_dataset_csv(datasets_root, dataset)
    _write_json(
        results_root
        / (
            "performances_"
            f"{dataset}_estimators{qualitative_examples_table.N_ESTIMATORS}"
            f"_depth{qualitative_examples_table.MAX_DEPTH}"
            f"_seed{qualitative_examples_table.SEED}.json"
        ),
        [
            {
                "selected_methods": ["mip", "cfmaps", "lire"],
            },
            {
                "query": [0.0, 1.0],
                "query_label": 0,
                "target_label": 1,
                "mip_cost": 1.0,
                "mip_cf": [1.0, 0.0],
                "cfmaps_cost": 2.0,
                "cfmaps_cf": [1.0, 1.0],
                "lire_cost": 3.0,
                "lire_valid": True,
                "lire_cf": [0.0, 0.0],
            },
            {
                "query": [2.0, 3.0],
                "query_label": 1,
                "target_label": 0,
                "mip_error": "Timed out after 900s",
                "cfmaps_cost": 4.0,
                "cfmaps_cf": [2.0, 2.0],
                "lire_cost": 5.0,
                "lire_valid": False,
                "lire_cf": [3.0, 3.0],
            },
        ],
    )

    monkeypatch.setattr(qualitative_examples_table, "DATASETS_ROOT", datasets_root)

    headers, examples = qualitative_examples_table.load_dataset_examples(
        dataset,
        [1, 2],
        results_root,
    )

    assert headers == ["f1", "f2"]
    assert examples[0].query == [0.0, 1.0]
    assert examples[0].methods["mip"].valid is True
    assert examples[0].methods["cfmaps"].cf == [1.0, 1.0]
    assert examples[1].methods["mip"].status == "timed_out"
    assert examples[1].methods["mip"].cf is None
    assert examples[1].methods["ftweak"].status == "not_run"
    assert examples[1].methods["lire"].valid is False


def test_main_writes_default_neurips_output(tmp_path: Path, monkeypatch) -> None:
    dataset = "Breast-Cancer-Wisconsin"
    datasets_root = tmp_path / "datasets"
    results_root = tmp_path / "results"
    output_root = tmp_path / "experiments" / "results" / "paper" / "tables"

    _write_dataset_csv(datasets_root, dataset)
    _write_json(
        results_root
        / (
            "performances_"
            f"{dataset}_estimators{qualitative_examples_table.N_ESTIMATORS}"
            f"_depth{qualitative_examples_table.MAX_DEPTH}"
            f"_seed{qualitative_examples_table.SEED}.json"
        ),
        [
            {
                "selected_methods": ["mip", "cfmaps", "ftweak", "lire"],
            },
            {
                "query": [0.0, 1.0],
                "query_label": 0,
                "target_label": 1,
                "mip_cost": 1.0,
                "mip_cf": [1.0, 0.0],
                "cfmaps_cost": 2.0,
                "cfmaps_cf": [1.0, 1.0],
                "ftweak_cost": 3.0,
                "ftweak_valid": False,
                "ftweak_cf": [0.0, 1.0],
                "lire_cost": 4.0,
                "lire_valid": True,
                "lire_cf": [0.0, 0.0],
            },
            {
                "query": [2.0, 3.0],
                "query_label": 1,
                "target_label": 0,
                "mip_cost": 5.0,
                "mip_cf": [2.0, 2.0],
                "cfmaps_cost": 6.0,
                "cfmaps_cf": [3.0, 3.0],
                "ftweak_cost": 7.0,
                "ftweak_valid": True,
                "ftweak_cf": [4.0, 4.0],
                "lire_cost": 8.0,
                "lire_valid": True,
                "lire_cf": [5.0, 5.0],
            },
            {
                "query": [4.0, 5.0],
                "query_label": 0,
                "target_label": 1,
                "mip_cost": 9.0,
                "mip_cf": [6.0, 6.0],
                "cfmaps_cost": 10.0,
                "cfmaps_cf": [7.0, 7.0],
                "ftweak_cost": 11.0,
                "ftweak_valid": True,
                "ftweak_cf": [8.0, 8.0],
                "lire_cost": 12.0,
                "lire_valid": True,
                "lire_cf": [9.0, 9.0],
            },
            {
                "query": [6.0, 7.0],
                "query_label": 1,
                "target_label": 0,
                "mip_cost": 13.0,
                "mip_cf": [10.0, 10.0],
                "cfmaps_cost": 14.0,
                "cfmaps_cf": [11.0, 11.0],
                "ftweak_cost": 15.0,
                "ftweak_valid": True,
                "ftweak_cf": [12.0, 12.0],
                "lire_cost": 16.0,
                "lire_valid": True,
                "lire_cf": [13.0, 13.0],
            },
        ],
    )

    monkeypatch.setattr(qualitative_examples_table, "DATASETS_ROOT", datasets_root)
    monkeypatch.setattr(qualitative_examples_table, "DEFAULT_OUTPUT_ROOT", output_root)
    monkeypatch.setattr(
        qualitative_examples_table,
        "parse_args",
        lambda: SimpleNamespace(
            datasets=[dataset],
            format="latex",
            output=None,
            results_root=results_root,
        ),
    )

    qualitative_examples_table.main()

    output_path = output_root / "qualitative_examples.tex"
    assert output_path.exists()

    rendered = output_path.read_text(encoding="utf-8")
    assert r"\caption{BC qualitative examples}" in rendered
    assert "CF-Maps" in rendered
    assert "Sample & Row" not in rendered
    assert r"Row & f1 & f2 & $L_1$ cost \\" in rendered
    assert r"\multicolumn{4}{l}{Sample \#4 (1-\textgreater{}0)} \\" in rendered
    assert r"Query & 6 & 7 & 0 \\" in rendered
    assert r"CF-Maps & 11 & 11 & 14 \\" in rendered
