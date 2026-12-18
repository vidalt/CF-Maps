# Reproducing the experiments

Use the [setup instructions](../README.md) and run commands from the repository root. All numbering follows the [arXiv manuscript](https://arxiv.org/pdf/2602.09128). Timings depend on the processor, compiler and solver. The paper used AMD EPYC 7532 nodes with 64 GB RAM.

## Data and configuration

The [processed datasets](../cfmaps/utils/src/resources/datasets/) are Breast-Cancer-Wisconsin (BC), COMPAS-ProPublica (CP), FICO (FI), Pima-Diabetes (PD) and Seeds (SE). See [data provenance](../cfmaps/utils/src/resources/datasets/README.txt). Each dataset has a feature list and full data file. CP and FI use fixed one-hot columns for the forest and separate categorical inputs for OCEAN.

[parameters.py](../experiments/parameters.py) defines an 80/20 train/test split, seeds 1–5, tree counts 5, 10, 20, 50 and 100, and maximum depths 2–7. Base experiment IDs run from 1 to 150. Dataset varies fastest, then tree count, then depth. Omitting `--seed` runs all five seeds. Preprocessing saves scikit-learn models in `experiments/forests/` and exports splits and trees under `cfmaps/utils/src/resources/`. Keep the same scikit-learn version when loading a saved model.

## Main comparison and scalability

```bash
bash run_all_experiments.sh
```

The launcher explicitly selects complete extraction (`--obj 6`) for the paper’s main comparison. It checks the solver, preprocesses the forests and runs CF-Maps, OCEAN, FT, LIRE, DiCE and EECE. It resumes incomplete main measurements and regenerates multi-norm timings. Raw output goes to `experiments/results/` and `experiments/multinorms/`. Inspect method error fields in the JSON before reporting measurements.

For only the 100-tree, depth-5 models used in Table 1 and Figures 3–4, run this subset instead of the full sweep.

```bash
for id in 96 97 98 99 100; do
    python -m experiments.BAExperiments --experiment "$id" --obj 6
    python -m experiments.Benchmarks --experiment "$id" --resume
    python -m experiments.cfmap --experiment "$((id - 95))"
done
```

The main runner and norm runner draw from the test split without replacement. When fewer than 1,000 rows are available, the sampler supplements them by independently drawing each feature from its observed values. CP and FI have enough test rows to avoid synthetic one-hot combinations. The norm runner times $L_1$, $L_2$ and $L_\infty$ on the same queries.

For the original implementation settings, append `--legacy-queries` to both `Benchmarks` and `cfmap`. This selects training rows for the main comparison and 50 test-based queries for the norm comparison. Changing the query set can change reported costs, examples and timings. Use `--resume-from PATH --methods METHOD` with `Benchmarks` to reuse queries and targets from a complete saved query list.

## Large forests and certification budgets

For an individual budgeted run, `python -m experiments.NPSExperiment --dataset BC --trees 100 --depth 8 --seed 1` defaults to objective 7 and one million certified regions. Override the budget with `--certification-limit` or select complete extraction with `--obj 6`.

Build both executables as described in the README. To run one configuration with complete extraction, three budgets and shared LIRE and EECE baselines, use

```bash
python -m experiments.run_nps_group --dataset BC --trees 100 --depth 8 --seed 1
```

For the full grid of 150 forest/seed combinations, run

```bash
set -euo pipefail
python -m experiments.grid | tail -n +2 | \
while read -r task dataset trees depth seed; do
    python -m experiments.run_nps_group --dataset "$dataset" \
        --trees "$trees" --depth "$depth" --seed "$seed"
done
```

The group runner sets the live-first extraction options, samples up to 100 test rows per seed, reuses completed objective-6 runs and refreshes objective-7 runs. Budgets are $10^4$, $10^5$ and $10^6$ certified regions. Results go to `experiments/results/nps/`. Use the summary command below to read them without rerunning extraction.

## Generate figures and tables

Run after collecting the corresponding measurements. Figures and tables go to `experiments/results/paper/`. The plotting scripts use available runs, so a subset can produce incomplete summaries.

| Paper output | Command or input |
| --- | --- |
| Figures 1, 6 and 8 | Illustration notebook below |
| Figure 2 | Conceptual workflow diagram with no measurements |
| Figure 3 | `python -m experiments.boxplot` |
| Table 1 and Figures 4, 5 and 7 | `python -m experiments.plot_figures` |
| Tables 2, 8 and 9 | `python -m experiments.summarize_nps_results --output-dir experiments/results/paper/tables/nps` |
| Table 3 | Dataset descriptions and dimensions from the processed inputs |
| Table 4 | `python -m experiments.qualitative_examples_table` |
| Table 5 | `python -m experiments.cfmap_kdtree_table --output experiments/results/paper/tables/kdtree.tex` |
| Tables 6 and 7 | `python -m experiments.heuristic_tables` |

Table 5 rebuilds the indices from the extraction files for IDs 96–100. The large-forest summary exports CSVs and one combined LaTeX table. For Table 2 use BC, PD and SE with the million-region budget and complete runs. Table 8 includes all datasets at that budget. Table 9 compares all three budgets.

The [illustration notebook](../examples/illustrations.ipynb) uses a small Python extraction and manually simplified regions. For a quick check, set `CFMAPS_ILLUSTRATION_STEP=0.02` before execution. The default spacing is 0.001.

```bash
python -m pip install -e '.[notebooks]'
python -m jupyter nbconvert --to notebook --execute examples/illustrations.ipynb \
    --ExecutePreprocessor.timeout=-1 --output-dir=experiments/results/paper \
    --output=illustrations.executed.ipynb
```
