import pytest

from experiments.helpers import _validate_rounded_split_levels


def test_ten_bin_feature_accepts_at_most_nine_thresholds() -> None:
    _validate_rounded_split_levels(
        {0: [float(value) for value in range(9)]},
        n_features=1,
        feature_types=["F"],
    )


def test_ten_bin_feature_rejects_ten_thresholds_with_feature_details() -> None:
    with pytest.raises(AssertionError, match=r"feature 0 .*found 10, maximum 9"):
        _validate_rounded_split_levels(
            {0: [float(value) for value in range(10)]},
            n_features=1,
            feature_types=["F"],
        )


@pytest.mark.parametrize(
    ("feature_type", "encoded_features"),
    [("B", None), ("F", "0")],
)
def test_binary_and_onehot_features_allow_only_one_threshold(
    feature_type: str, encoded_features: str | None
) -> None:
    with pytest.raises(AssertionError, match=r"binary/one-hot.*maximum 1"):
        _validate_rounded_split_levels(
            {0: [0.0, 1.0]},
            n_features=1,
            feature_types=[feature_type],
            encoded_features_str=encoded_features,
        )
