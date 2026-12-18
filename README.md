# CF-Maps

Experiments for [**Counterfactual Maps: What They Are and How to Find Them**](https://arxiv.org/abs/2602.09128) by Awa Khouna, Julien Ferry and Thibaut Vidal.

CF-Maps extracts regions of a random forest, indexes them by class in KD-trees and projects a query onto the nearest target region. The default for random forests is **CF-Maps(B) with a budget of 1,000,000 certified regions**. Extraction ends sooner if the entire map is certified. Use `explain_with_bounds` to check whether an L1 counterfactual is provably optimal.

## Setup

Run from the repository root with Python 3.12 or 3.13, GNU Make and a C++17 compiler. Use a Bash shell on macOS or Linux. Windows users can try a Linux environment such as WSL. The native extractor is built locally.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[experiments,test]'
make -C cfmaps/utils/src/born_again_dp BIN_NAME=bornAgain6
make -C cfmaps/utils/src/born_again_dp BIN_NAME=bornAgain7
python -m pytest -q
```

The full comparison requires a working Gurobi license for OCEAN. For CF-Maps alone install `python -m pip install -e .` and run the two build commands. The C++ extractor uses ` -obj 6` for complete extraction and ` -obj 7` for budgeted extraction. Both executable names use the same sources.

## Use your own data

The [new dataset notebook](examples/new_dataset.ipynb) trains a forest on Iris, builds a map and verifies a counterfactual. It also shows where to substitute a CSV. Install notebook support with `python -m pip install -e '.[notebooks]'`.

For a fitted random forest, use `CFMapsGenerator(forest, data=X_train)`. Set `certification_limit=100_000` to try a smaller budget or `backend="complete"` for exhaustive extraction. Call `train_kdtree()` once before querying.

## First run

Train five depth-2 trees on Breast-Cancer-Wisconsin, verify certified predictions against the forest and run 1,000 CF-Maps queries without a solver.

```bash
python -m experiments.BAExperiments --experiment 1 --seed 1
python -m experiments.Benchmarks --experiment 1 --seed 1 --methods cfmaps
```

Preprocessing defaults to `--obj 7 --certification-limit 1000000`. Pass `--obj 6` for the paper's complete baseline. The two settings use the same output paths, so rerun the benchmark without `--resume` when switching.

The timings and answers appear in `experiments/results/`. To add the five baselines after installing the experiment dependencies and configuring Gurobi, run the second command with `--resume` in place of `--methods cfmaps`.

## Reproduce the paper

- Run `bash run_all_experiments.sh` for the main comparison and multi-norm timings. This is a computationally expensive sweep of 750 forests. To ensure using the same exact queries as in the paper, run `bash run_all_experiments.sh --legacy-queries`.
- Follow the [reproduction guide](docs/reproducibility.md) for the large-forest study, individual runs, figures and tables.
- See [third-party sources](docs/third-party.md) for attribution. The project [license](LICENSE) limits use to research, development and teaching and provides a contact for commercial licensing.


## Citation

```bibtex
@inproceedings{khouna2026counterfactual,
  title     = {Counterfactual Maps: What They Are and How to Find Them},
  author    = {Khouna, Awa and Ferry, Julien and Vidal, Thibaut},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {39},
  year      = {2026},
  url       = {https://openreview.net/forum?id=Oc0x3mRg64}
}
```
