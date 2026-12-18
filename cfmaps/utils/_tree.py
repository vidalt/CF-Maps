import numpy as np
from sklearn.tree import DecisionTreeClassifier

from cfmaps.utils._rectangles import HRectangle


def tree_parser(
    tree: DecisionTreeClassifier,
) -> dict[int, list[HRectangle]]:
    """
    Parse a decision tree and return a list of rectangles and their corresponding class labels.
    Each rectangle corresponds to a leaf node in the tree.
    """
    n_features = tree.n_features_in_
    n_classes: int = int(tree.n_classes_)  # type: ignore
    rectangles: dict[int, list[HRectangle]] = {i: [] for i in range(n_classes)}
    tree_ = tree.tree_
    feature = tree_.feature  # type: ignore
    threshold = tree_.threshold  # type: ignore
    value = tree_.value  # type: ignore
    children_left = tree_.children_left  # type: ignore
    children_right = tree_.children_right  # type: ignore

    stack: list[tuple[int, list[int]]] = [(0, [])]
    node_id = 0
    node_path = []
    lbs = np.zeros(n_features, dtype=np.float64)
    ubs = np.ones(n_features, dtype=np.float64)
    while len(stack) > 0:
        node_id, node_path = stack.pop()
        node_path.append(node_id)
        is_split_node = children_left[node_id] != children_right[node_id]  # type: ignore
        if is_split_node:
            stack.append((children_right[node_id], node_path.copy()))  # type: ignore
            stack.append((children_left[node_id], node_path.copy()))  # type: ignore
            del node_path
        else:
            class_label = np.argmax(value[node_id])
            i = 0
            while i <= len(node_path) - 2:
                id = node_path[i]
                next_id = node_path[i + 1]
                if children_left[id] == next_id:
                    ubs[feature[id]] = threshold[id]
                elif children_right[id] == next_id:
                    lbs[feature[id]] = threshold[id]
                else:
                    raise ValueError(f"Invalid node path: {node_path}")
                i += 1

            rectangles[int(class_label)].append(
                HRectangle(
                    lbs.copy(),
                    ubs.copy(),
                    name=f"Leaf {node_id} (class {class_label})",
                    class_label=int(class_label),
                    leaf_id=node_id,
                )
            )
            node_path.pop()
            lbs = np.zeros(n_features)
            ubs = np.ones(n_features)

    return rectangles
