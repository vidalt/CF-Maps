import numpy as np

from experiments.eece_adapter import is_feasible_eece_cf
from experiments.resume_nps_eece import shard_for_group


def test_eece_feasibility_checks_discrete_values_and_onehot_groups() -> None:
    feature_types = ["D", "E", "E"]
    possible_values = [[0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 1.0]]
    lower = np.zeros(3)
    upper = np.array([2.0, 1.0, 1.0])

    valid, error = is_feasible_eece_cf(
        np.array([2.0, 1.0, 0.0]),
        feature_types,
        possible_values,
        [[1, 2]],
        lower,
        upper,
    )
    assert valid
    assert error == ""

    valid, error = is_feasible_eece_cf(
        np.array([1.5, 0.5, 0.5]),
        feature_types,
        possible_values,
        [[1, 2]],
        lower,
        upper,
    )
    assert not valid
    assert "discrete" in error


def test_eece_sharding_is_stable_and_in_range() -> None:
    key = ("Seeds", 1000, 10, 1)
    assert shard_for_group(key, 30) == shard_for_group(key, 30)
    assert 0 <= shard_for_group(key, 30) < 30
