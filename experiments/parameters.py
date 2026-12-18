"""Experiment grids, runtime defaults, dataset metadata, and output paths."""

from pathlib import Path
from typing import Literal, Union

import pandas as pd

from cfmaps.utils._BAWrapper import DEFAULT_CERTIFICATION_LIMIT

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BA_TREES_DIR = PROJECT_ROOT / "cfmaps" / "utils"
BA_RESOURCES_DIR = BA_TREES_DIR / "src" / "resources"
BA_DATASETS_DIR = BA_RESOURCES_DIR / "datasets"
BA_FORESTS_DIR = BA_RESOURCES_DIR / "forests"
EXPERIMENT_FORESTS_DIR = SCRIPT_DIR / "forests"
RESULTS_DIR = SCRIPT_DIR / "results"


# Datasets used in the experiment grid
DATASETS = [
    "Breast-Cancer-Wisconsin",
    "COMPAS-ProPublica",
    "FICO",
    "Pima-Diabetes",
    "Seeds",
]
# 5 n_estimators
N_ESTIMATORS = [5, 10, 20, 50, 100]
DEFAULT_N_ESTIMATORS = 100
# 6 max_depth values
MAX_DEPTHS = [2, 3, 4, 5, 6, 7]
DEFAULT_MAX_DEPTH = 5
# 5 seeds
SEEDS = [1, 2, 3, 4, 5]

TOTAL_BASE_EXPERIMENTS = len(DATASETS) * len(N_ESTIMATORS) * len(MAX_DEPTHS)
TOTAL_EXPERIMENTS = TOTAL_BASE_EXPERIMENTS * len(SEEDS)

# Number of samples to use for the experiments
N_SAMPLES = 1000
METHOD_TIMEOUT_SECONDS = 900
TIMEOUT = METHOD_TIMEOUT_SECONDS
SUPPORTED_METHODS = ("mip", "cfmaps", "ftweak", "lire", "dice", "eece")
IMPLICIT_VALID_METHODS = frozenset({"mip", "cfmaps"})


encoded_features = {
    # the indices of the encoded features for each dataset, separated by ';' for each group of features
    "COMPAS-ProPublica": "4,5,6,7;8,9,10,11,12",
    "FICO": "4,5,6,7;8,9,10;11,12,13;14,15,16;17,18,19;20,21,22",
}

columns_compas = pd.MultiIndex.from_tuples(
    [
        ("sex:Female", ""),
        ("juvenile-felonies:=0", ""),
        ("juvenile-misdemeanors:=0", ""),
        ("juvenile-crimes:=0", ""),
        ("priors", "priors:=0"),
        ("priors", "priors:=1"),
        ("priors", "priors:2-3"),
        ("priors", "priors:>3"),
        ("age", "age<21"),
        ("age", "21<=age<23"),
        ("age", "23<=age<26"),
        ("age", "26<=age<46"),
        ("age", "46<=age<inf"),
    ],
)

columns_fico = pd.MultiIndex.from_tuples(
    [
        ("NumSatisfactoryTrades<0.5", ""),
        ("Inquiry<0.75", ""),
        ("Utilization<0.6", ""),
        ("TradeWBalance<0.33", ""),
        ("ExternalRiskEstimate", "ExternalRiskEstimate<0.49"),
        ("ExternalRiskEstimate", "0.49<=ExternalRiskEstimate<0.65"),
        ("ExternalRiskEstimate", "0.65<=ExternalRiskEstimate<0.80"),
        ("ExternalRiskEstimate", "0.80<=ExternalRiskEstimate<inf"),
        ("TradeOpenTime", "TradeOpenTime<0.6"),
        ("TradeOpenTime", "0.6<=TradeOpenTime<0.85"),
        ("TradeOpenTime", "0.85<=TradeOpenTime<inf"),
        ("TradeFrequency", "TradeFrequency<0.45"),
        ("TradeFrequency", "0.45<=TradeFrequency<0.6"),
        ("TradeFrequency", "0.6<=TradeFrequency<inf"),
        ("Delinquency", "Delinquency<0.55"),
        ("Delinquency", "0.55<=Delinquency<0.75"),
        ("Delinquency", "0.75<=Delinquency<inf"),
        ("Installment", "Installment<0.5"),
        ("Installment", "0.5<=Installment<0.7"),
        ("Installment", "0.7<=Installment<inf"),
        ("RevolvingBalance", "RevolvingBalance<0.4"),
        ("RevolvingBalance", "0.4<=RevolvingBalance<0.6"),
        ("RevolvingBalance", "0.6<=RevolvingBalance<inf"),
    ],
)


features_order = {
    "COMPAS-ProPublica": (
        [
            "sex:Female",
            "juvenile-felonies:=0",
            "juvenile-misdemeanors:=0",
            "juvenile-crimes:=0",
            "priors",
            "age",
        ],
        columns_compas,
    ),
    "FICO": (
        [
            "NumSatisfactoryTrades<0.5",
            "Inquiry<0.75",
            "Utilization<0.6",
            "TradeWBalance<0.33",
            "ExternalRiskEstimate",
            "TradeOpenTime",
            "TradeFrequency",
            "Delinquency",
            "Installment",
            "RevolvingBalance",
        ],
        columns_fico,
    ),
}

# For the boxplot figures
boxplot_datasets = DATASETS
NORMS: list[Union[int, Literal["inf"]]] = [1, 2, "inf"]
K_CF = N_SAMPLES
ALPHAS = {"1": 0.1, "2": 0.4, "inf": 0.7}

MULTINORMS_DIR = SCRIPT_DIR / "multinorms"
NPS_RESULTS_DIR = RESULTS_DIR / "nps"
PAPER_DIR = RESULTS_DIR / "paper"
FIGURES_DIR = PAPER_DIR / "figures"
TABLES_DIR = PAPER_DIR / "tables"
TEST_SIZE = 0.2
RF_N_JOBS = 4
DEFAULT_LEARNER = "kdtree"
NPS_QUERIES = 100
NPS_BA_TIMEOUT = 27000
NPS_DEPTHS = (8, 10, 12)
NPS_CONFIGURATIONS = ((100, 8), (100, 10), (100, 12), (200, 10), (500, 10), (1000, 10))
CERTIFICATION_BUDGETS = (10_000, 100_000, DEFAULT_CERTIFICATION_LIMIT)
NPS_OBJECTIVE_BUDGETS = ((6, None), *((7, budget) for budget in CERTIFICATION_BUDGETS))
DATASET_LABELS = dict(zip(DATASETS, ("BC", "CP", "FI", "PD", "SE"), strict=True))
DATASET_ALIASES = {code: dataset for dataset, code in DATASET_LABELS.items()}
LOG_EVERY = 100
DICE_METHOD = "genetic"
DICE_TOTAL_CFS = 1
DICE_INITIALIZATION = "kdtree"
DICE_MAXITERATIONS = 5000
DICE_THRESH = 1e-3
DICE_POSTHOC_SPARSITY = 0.0

# plot_figures.py
METHOD_LABELS = {
    "mip": "OCEAN",
    "cfmaps": "CF-Maps",
    "lire": "LIRE",
    "ftweak": "FT",
    "dice": "DiCE",
    "eece": "EECE",
}
METHOD_ORDER = ("mip", "cfmaps", "lire", "ftweak", "dice", "eece")
SCALABILITY_METHODS = METHOD_ORDER
METHOD_MATCH_ORDER = tuple(sorted(METHOD_LABELS, key=len, reverse=True))
METHODS_WITHOUT_BUILD = frozenset({"ftweak"})
COST_EQUALITY_ATOL = 1e-4
NUMCF_SHUFFLE_SEED = 42
METHOD_COLORS = {
    "mip": "#4E79A7",
    "cfmaps": "#F28E2B",
    "lire": "#59A14F",
    "ftweak": "#E15759",
    "dice": "#B07AA1",
    "eece": "#76B7B2",
}
METHOD_LINESTYLES = {
    "mip": "-",
    "cfmaps": "-",
    "lire": "-",
    "ftweak": "--",
    "dice": "-.",
    "eece": ":",
}
TABLE1_DATASET_LABELS = DATASET_LABELS
TABLE1_DATASET_ORDER = tuple(boxplot_datasets)
TABLE1_ERROR_METRICS = ("overall_error", "overall_error_pct")

# qualitative_examples_table.py
QUALITATIVE_SAMPLES: dict[str, list[int]] = {
    "Breast-Cancer-Wisconsin": [1, 2, 3, 4],
}
QUALITATIVE_SAMPLE_COUNT = 4
QUALITATIVE_SEED = 1
QUALITATIVE_N_ESTIMATORS = DEFAULT_N_ESTIMATORS
QUALITATIVE_MAX_DEPTH = DEFAULT_MAX_DEPTH
QUALITATIVE_METHODS: list[tuple[str, str]] = [
    ("mip", "OCEAN"),
    ("cfmaps", "CF-Maps"),
    ("ftweak", "FT"),
    ("lire", "LiRE"),
    ("dice", "DiCE"),
    ("eece", "EECE"),
]

# heuristic_tables.py
HEURISTIC_TABLE_DATASETS = (
    ("Breast-Cancer-Wisconsin", "Breast-Cancer (BC)"),
    ("COMPAS-ProPublica", "COMPAS (CP)"),
    ("FICO", "FICO (FI)"),
    ("Pima-Diabetes", "Pima-Diabetes (PD)"),
    ("Seeds", "Seeds (SE)"),
)
HEURISTIC_TABLE_METHODS = ("ftweak", "lire", "dice", "eece")

# cfmap_kdtree_table.py
KDTREE_TABLE_NORMS: list[int | Literal["inf"]] = [1]
NORM_LABELS: dict[int | Literal["inf"], str] = {
    1: r"$\mathrm{CFMap}_{L_1}$",
    2: r"$\mathrm{CFMap}_{L_2}$",
    "inf": r"$\mathrm{CFMap}_{L_\inf}$",
}

EECE_SOURCE = PROJECT_ROOT / "third_party" / "EECE" / "CFGenerators-non-parallelized.py"
