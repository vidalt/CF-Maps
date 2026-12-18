from typing import Any, Literal, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from cfmaps.models import (
    BaseClassifier,
    BruteForceClassifier,
    LpKdTreeClassifier,
)
from cfmaps.utils._BAWrapper import certification_budget, extract_forest_regions
from cfmaps.utils._rectangles import HRectangle
from cfmaps.utils._tree import tree_parser
from cfmaps.utils.TreeParser import parse_rf


class CFMapsGenerator:
    """Build a map from a fitted forest, decision tree or supplied regions.

    Forests default to budgeted extraction with one million certified leaves.
    Supply training data for live-first exploration and empirical feature bounds,
    or set bounds explicitly. Use backend="complete" for exhaustive extraction.
    Target classes are positions in the fitted classifier's classes_ array.
    """

    __epsilon = np.finfo(float).eps

    def __init__(
        self,
        clf: Optional[DecisionTreeClassifier | RandomForestClassifier] = None,
        norm: int | Literal["inf"] = 1,
        bounds: list[tuple[float, float]] | None = None,
        feature_types: list[Literal["F", "D", "E", "B"]] | None = None,
        feature_possible_values: list[list[float]] | None = None,
        backend: Literal["budgeted", "complete", "python", "lire"] = "budgeted",
        data: np.ndarray[Any, np.dtype[np.float64]] | None = None,
        rectangles: list[list[HRectangle]] | None = None,
        onehot_groups: list[list[int]] | None = None,
        certification_limit: int | None = None,
    ) -> None:
        assert clf is not None or rectangles is not None, (
            "Either a classifier (DecisionTreeClassifier or RandomForestClassifier) "
            "or rectangles must be provided."
        )
        self.onehot_groups = onehot_groups
        self.certification_limit: int | None = None
        if certification_limit is not None and (
            backend != "budgeted"
            or rectangles is not None
            or not isinstance(clf, RandomForestClassifier)
        ):
            raise ValueError("certification_limit requires a budgeted random forest.")
        if rectangles is None and isinstance(clf, RandomForestClassifier) and backend in (
            "budgeted", "complete"
        ):
            self.clf = clf
            objective = 7 if backend == "budgeted" else 6
            self.certification_limit = certification_budget(objective, certification_limit)
            rectangles = extract_forest_regions(
                clf,
                bounds=bounds,
                data=data,
                feature_types=feature_types,
                onehot_groups=onehot_groups,
                objective=objective,
                certification_limit=self.certification_limit,
            )
            if feature_types is not None and feature_possible_values is None:
                if data is None and any(t != "F" for t in feature_types):
                    raise ValueError("Supply data or feature_possible_values for discrete features.")
                feature_possible_values = [
                    [] if t == "F" else np.unique(np.asarray(data)[:, j]).tolist()
                    for j, t in enumerate(feature_types)
                ]
        if rectangles is not None:
            self.rectangles = rectangles
            self.n_classes = len(rectangles)
            first = next((group[0] for group in rectangles if group), None)
            if first is None:
                raise ValueError("No regions intersect the supplied bounds.")
            self.n_inputs = len(first.lb)
            self.feature_types = feature_types
            self.fpv = feature_possible_values
            self.norm = norm
            self.generators: list[BaseClassifier] = []
            self.uncertified_generator: LpKdTreeClassifier | None = None
            self.__update_rectangles_with_types()
            self.n_rectangles = [len(r) for r in rectangles]
            return
        self.clf = clf
        if isinstance(clf, RandomForestClassifier):
            # Parse the Random Forest classifier to extract rectangles
            self.rectangles = parse_rf(
                clf,
                bounds=bounds,
                backend=backend,
                data=data,
            )
        elif clf is not None:
            self.rectangles = tree_parser(clf)
        self.feature_types = feature_types
        self.fpv = feature_possible_values
        self.n_classes: int = int(clf.n_classes_)  # type: ignore
        self.__update_rectangles_with_types()
        self.n_rectangles: list[int] = [
            len(self.rectangles[i]) for i in range(self.n_classes)
        ]
        self.n_inputs = clf.n_features_in_  # type: ignore
        self.norm: int | Literal["inf"] = norm
        self.generators: list[BaseClassifier] = []
        self.uncertified_generator: LpKdTreeClassifier | None = None

    def predict(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        desired_class: int = 0,
    ) -> tuple[list[HRectangle], list[int]]:
        """Return the nearest target-class rectangles and their leaf IDs."""
        if len(self.generators) == 0:
            msg = (
                "No generators have been trained yet. "
                "Call train_kdtree() or train_brute_force() "
                "before predicting."
            )
            raise ValueError(msg)
        single_query = len(x.shape) == 1
        if single_query:
            x = x.reshape(1, -1)
        if len(x.shape) != 2:
            raise ValueError("Input data must be 2D array")
        if x.shape[1] != self.n_inputs:
            raise ValueError(f"Input data must have {self.n_inputs} features")
        predicted = self.generators[desired_class].predict(x)
        generator_rectangles = getattr(
            self.generators[desired_class],
            "rectangles",
            self.rectangles[desired_class],
        )
        rectangles: list[HRectangle] = [
            generator_rectangles[predicted[i]] for i in range(x.shape[0])
        ]
        leaves: list[int] = [r.leaf_id for r in rectangles]
        return rectangles, leaves

    def project_on_rectangles(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        rectangles: list[HRectangle],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """
        Project the input data on the given rectangles.
        """
        if len(x.shape) == 1:
            rect = rectangles[0]
            x_proj = np.clip(x, rect.lb, rect.ub)
            return x_proj
        X_proj = np.zeros_like(x)
        for i in range(x.shape[0]):
            rect = rectangles[i]
            x_proj = np.clip(x[i], rect.lb, rect.ub)
            X_proj[i] = x_proj
        return X_proj

    def explain(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        desired_class: int = 0,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """
        Generate counterfactual explanations for the input data.
        """
        rectangles, _ = self.predict(
            x,
            desired_class=desired_class,
        )
        X_cf = self.project_on_rectangles(x, rectangles)
        # rounding for discrete and binary features
        if len(X_cf.shape) == 1:
            for j in range(X_cf.shape[0]):
                if self.feature_types is not None and self.feature_types[j] in [
                    "D",
                    "B",
                ]:
                    X_cf[j] = round(X_cf[j])
            X_cf = self.__ensure_encoded_features(x, X_cf, rectangle=rectangles[0])
            return X_cf
        for i in range(X_cf.shape[0]):
            for j in range(X_cf.shape[1]):
                if self.feature_types is not None and self.feature_types[j] in [
                    "D",
                    "B",
                ]:
                    X_cf[i, j] = round(X_cf[i, j])
        X_cf = self.__ensure_encoded_features(x, X_cf, rectangle=rectangles[0])
        return X_cf

    def __ensure_encoded_features(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        x_cf: np.ndarray[Any, np.dtype[np.float64]],
        rectangle: HRectangle,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        if self.onehot_groups is None:
            return x_cf
        if len(x_cf.shape) == 1:
            x_cf_reshaped = x_cf.reshape(1, -1)
            x_reshaped = x.copy().reshape(1, -1)
        else:
            x_cf_reshaped = x_cf
            x_reshaped = x
        # For the groups of encode features, ensure that the sum of the features is 1.
        X_cf = x_cf_reshaped.copy()
        for j, (x_cf_row, x_row) in enumerate(zip(x_cf_reshaped, x_reshaped)):
            for group in self.onehot_groups:
                idxs_up = []
                idxs_down = []
                for idx in group:
                    if np.isclose(rectangle.lb[idx], 0.0):  # type: ignore
                        idxs_down.append(idx)
                    if np.isclose(rectangle.ub[idx], 1.0):  # type: ignore
                        idxs_up.append(idx)
                # ensure that the sum of the features in the group is 1
                group_sum = np.sum(x_cf_row[group])  # type: ignore
                if group_sum != 1.0:
                    # get the indexes where x and x_cf differ in the group
                    diff = x_cf_row[group] - x_row[group]  # type: ignore
                    # if the sum is greater than 1, set the feature with the largest difference to 1 and the rest to 0
                    max_diff_index = np.argmax(np.abs(diff))  # type: ignore
                    tweaked_up: bool = diff[max_diff_index] >= 0.0  # type: ignore
                    idx = group[max_diff_index]  # type: ignore
                    if not tweaked_up:
                        idx = idxs_up[np.where(max_diff_index != idxs_up)[0][0]]  # type: ignore
                    x_cf_row[group] = 0.0  # type: ignore
                    x_cf_row[idx] = 1.0  # type: ignore
                assert np.isclose(np.sum(x_cf_row[group]), 1.0), (  # type: ignore
                    f"The sum of the features in the group {group} must be 1,"
                    f" but got {np.sum(x_cf_row[group])} for the counterfactual {x_cf_row}"  # type: ignore
                    f" and the original input {x_row}."
                )
            X_cf[j] = x_cf_row

        return X_cf if len(x_cf.shape) > 1 else X_cf[0]

    def __update_rectangles_with_types(self) -> None:
        """
        Update the rectangles using the feature types.

        This method updates the rectangles by setting the bounds of discrete and binary features
        to be integers. It also ensures that the bounds of categorical features are within the
        range of the number of categories. The encoded features are considered as binary features.
        """
        if self.feature_types is None:
            return
        for i in range(self.n_classes):
            invalid_rectangles: list[tuple[int, HRectangle]] = []
            for idx, rect in enumerate(self.rectangles[i]):
                for j, ftype in enumerate(self.feature_types):
                    fpv_j = np.asarray(self.fpv[j] if self.fpv is not None else None)
                    if len(fpv_j) == 0:
                        continue
                    if ftype in ["D", "B", "E"]:  # not continuous feature
                        lb_ind = np.searchsorted(fpv_j, rect.lb[j], side="left")  # type: ignore
                        rect.lb[j] = fpv_j[lb_ind] - self.__epsilon
                        ub_ind = np.searchsorted(fpv_j, rect.ub[j], side="right")  # type: ignore
                        rect.ub[j] = fpv_j[ub_ind - 1] + self.__epsilon
                if any(rect.lb > rect.ub):
                    invalid_rectangles.append((idx, rect))
            # remove invalid rectangles
            for idx, rect in reversed(invalid_rectangles):
                self.rectangles[i].pop(idx)

    def train_brute_force(
        self,
    ) -> None:
        """
        Train the Brute Force classifier.
        """
        self.generators = []
        self.train_data = {}
        for i in range(self.n_classes):
            certified = [r for r in self.rectangles[i] if r.certified]
            if not certified:
                raise ValueError(f"Class {i} has no certified rectangles.")
            bf = BruteForceClassifier(
                rectangles=certified,
                norm=self.norm,
                encoded_features=self.onehot_groups,
            )
            self.generators.append(bf)

    def train_kdtree(
        self,
    ) -> None:
        """
        Train one KD-tree per class over certified rectangles and, when present,
        one additional KD-tree over all uncertified rectangles.
        """
        self.generators = []
        uncertified: list[HRectangle] = []
        for i in range(self.n_classes):
            certified = [
                rectangle
                for rectangle in self.rectangles[i]
                if getattr(rectangle, "certified", True)
            ]
            uncertified.extend(
                rectangle
                for rectangle in self.rectangles[i]
                if not getattr(rectangle, "certified", True)
            )
            if not certified:
                raise ValueError(f"Class {i} has no certified rectangles.")
            kd = LpKdTreeClassifier(
                rectangles=certified,
                norm=self.norm,
                encoded_features=self.onehot_groups,
            )
            kd.build()
            self.generators.append(kd)
        self.uncertified_generator = None
        if uncertified:
            self.uncertified_generator = LpKdTreeClassifier(
                rectangles=uncertified,
                norm=self.norm,
                encoded_features=self.onehot_groups,
            )
            self.uncertified_generator.build()

    def explain_with_bounds(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        desired_class: int,
    ) -> dict[str, Any]:
        """Return a certified CF upper bound and an uncertified-region lower bound.

        The nearest certified rectangle of ``desired_class`` supplies a valid
        counterfactual and hence an upper bound.  Any omitted target rectangle
        must lie in the union of uncertified leaves, so the distance to that
        union is a lower bound.  The returned CF is certified optimal whenever
        the upper bound is no larger than the lower bound.
        """
        if self.norm != 1:
            raise ValueError("Bounded CFMaps queries currently require the L1 norm.")
        point = np.asarray(x, dtype=np.float64).reshape(-1)
        if not 0 <= desired_class < len(self.generators):
            raise ValueError(f"Invalid desired class {desired_class}.")
        target = self.generators[desired_class]
        if not isinstance(target, LpKdTreeClassifier) or target.tree is None:
            raise ValueError("Call train_kdtree() before explain_with_bounds().")

        target_index, upper_bound = target.tree.nearest_rectangle_with_distance(point)
        target_rectangle = target.rectangles[target_index]
        counterfactual = self.project_on_rectangles(point, [target_rectangle])
        for feature in range(counterfactual.shape[0]):
            if self.feature_types is not None and self.feature_types[feature] in (
                "D",
                "B",
            ):
                counterfactual[feature] = round(counterfactual[feature])
        counterfactual = self.__ensure_encoded_features(
            point, counterfactual, rectangle=target_rectangle
        )
        # Use the distance of the counterfactual actually returned to the caller.
        # Rounding discrete values or repairing a one-hot group can only turn the
        # rectangle distance into a (still valid) conservative upper bound.
        upper_bound = float(np.linalg.norm(counterfactual - point, ord=1))
        for group in self.onehot_groups or []:
            if int(np.argmax(counterfactual[group])) != int(np.argmax(point[group])):
                # Changing a one-hot category has raw L1 cost two but represents
                # one categorical feature change in the experiment metric.
                upper_bound -= 1.0

        raw_uncertified_distance = upper_bound
        nearest_uncertified_leaf_id: int | None = None
        if self.uncertified_generator is not None:
            assert self.uncertified_generator.tree is not None
            uncertified_index, raw_uncertified_distance = (
                self.uncertified_generator.tree.nearest_rectangle_with_distance(point)
            )
            nearest_uncertified_leaf_id = self.uncertified_generator.rectangles[
                uncertified_index
            ].leaf_id

        # Once a feasible target CF with cost U is known, min(U, d_uncertified)
        # is the tightest usable lower bound.  Keeping the raw distance separately
        # makes the optimality certificate auditable without producing a negative
        # interval width when d_uncertified > U.
        lower_bound = min(upper_bound, raw_uncertified_distance)
        tolerance = 1e-12 * max(1.0, abs(upper_bound), abs(raw_uncertified_distance))
        return {
            "counterfactual": counterfactual,
            "upper_bound": float(upper_bound),
            "lower_bound": float(lower_bound),
            "raw_uncertified_distance": float(raw_uncertified_distance),
            "certified_optimal": bool(
                upper_bound <= raw_uncertified_distance + tolerance
            ),
            "target_leaf_id": target_rectangle.leaf_id,
            "nearest_uncertified_leaf_id": nearest_uncertified_leaf_id,
        }
