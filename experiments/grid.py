"""Resolve scheduler task IDs from the grids in parameters.py."""

import argparse

from experiments.parameters import (
    DATASET_ALIASES,
    NPS_CONFIGURATIONS,
    SEEDS,
)


def configurations():
    return [
        (dataset, trees, depth, seed)
        for trees, depth in NPS_CONFIGURATIONS
        for dataset in DATASET_ALIASES
        for seed in SEEDS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("nps",), default="nps")
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    rows = configurations()
    if args.task is not None:
        if not 0 <= args.task < len(rows):
            parser.error(f"task must be in 0..{len(rows) - 1}")
        print(*rows[args.task])
    else:
        print("task\tdataset\ttrees\tdepth\tseed")
        for task, row in enumerate(rows):
            print(task, *row, sep="\t")


if __name__ == "__main__":
    main()
