import numpy as np

from cfmaps.cfgenerator.cfmaps import CFMapsGenerator
from cfmaps.utils._rectangles import HRectangle


def rectangle(
    low: float, high: float, label: int, leaf_id: int, certified: bool = True
) -> HRectangle:
    return HRectangle(
        lb=np.array([low], dtype=float),
        ub=np.array([high], dtype=float),
        name=f"r{leaf_id}",
        class_label=label,
        leaf_id=leaf_id,
        certified=certified,
    )


def test_certified_target_wins_and_proves_optimality() -> None:
    generator = CFMapsGenerator(
        rectangles=[
            [rectangle(0.0, 1.0, 0, 0)],
            [
                rectangle(4.0, 5.0, 1, 1),
                rectangle(8.0, 9.0, 1, 2, certified=False),
            ],
        ],
        norm=1,
    )
    generator.train_kdtree()

    result = generator.explain_with_bounds(np.array([2.0]), desired_class=1)

    assert result["upper_bound"] == 2.0
    assert result["lower_bound"] == 2.0
    assert result["raw_uncertified_distance"] == 6.0
    assert result["certified_optimal"] is True
    np.testing.assert_array_equal(result["counterfactual"], np.array([4.0]))


def test_near_uncertified_region_leaves_nonzero_optimality_gap() -> None:
    generator = CFMapsGenerator(
        rectangles=[
            [rectangle(0.0, 1.0, 0, 0)],
            [
                rectangle(8.0, 9.0, 1, 1),
                rectangle(3.0, 4.0, 1, 2, certified=False),
            ],
        ],
        norm=1,
    )
    generator.train_kdtree()

    result = generator.explain_with_bounds(np.array([2.0]), desired_class=1)

    assert result["upper_bound"] == 6.0
    assert result["lower_bound"] == 1.0
    assert result["certified_optimal"] is False
