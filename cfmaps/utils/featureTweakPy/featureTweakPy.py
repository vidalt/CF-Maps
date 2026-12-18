import numpy as np
import pandas as pd
import copy
import scipy.stats


def search_path(estimator, class_labels, aim_label):
    """
    return path index list containing [{leaf node id, inequality symbol, threshold, feature index}].
    estimator: decision tree
    maxj: the number of selected leaf nodes
    """
    """ select leaf nodes whose outcome is aim_label """
    children_left = estimator.tree_.children_left  # information of left child node
    children_right = estimator.tree_.children_right
    feature = estimator.tree_.feature
    threshold = estimator.tree_.threshold
    # leaf nodes ID
    leaf_nodes = np.where(children_left == -1)[0]
    # outcomes of leaf nodes
    leaf_values = estimator.tree_.value[leaf_nodes].reshape(
        len(leaf_nodes), len(class_labels)
    )
    # select the leaf nodes whose outcome is aim_label
    leaf_nodes = leaf_nodes[np.where(leaf_values[:, aim_label] >= 0.5)[0]]
    """ search the path to the selected leaf node """
    paths = {}
    for leaf_node in leaf_nodes:
        """ correspond leaf node to left and right parents """
        child_node = leaf_node
        parent_node = -100  # initialize
        parents_left = []
        parents_right = []
        while parent_node != 0:
            if np.where(children_left == child_node)[0].shape == (0,):
                parent_left = -1
                parent_right = np.where(children_right == child_node)[0][0]
                parent_node = parent_right
            elif np.where(children_right == child_node)[0].shape == (0,):
                parent_right = -1
                parent_left = np.where(children_left == child_node)[0][0]
                parent_node = parent_left
            parents_left.append(parent_left)
            parents_right.append(parent_right)
            """ for next step """
            child_node = parent_node
        # nodes dictionary containing left parents and right parents
        paths[leaf_node] = (parents_left, parents_right)

    path_info = {}
    for i in paths:
        node_ids = []  # node ids used in the current node
        # inequality symbols used in the current node
        inequality_symbols = []
        thresholds = []  # thretholds used in the current node
        features = []  # features used in the current node
        parents_left, parents_right = paths[i]
        for idx in range(len(parents_left)):
            if parents_left[idx] != -1:
                """ the child node is the left child of the parent """
                node_id = parents_left[idx]  # node id
                node_ids.append(node_id)
                inequality_symbols.append(0)
                thresholds.append(threshold[node_id])
                features.append(feature[node_id])
            elif parents_right[idx] != -1:
                """ the child node is the right child of the parent """
                node_id = parents_right[idx]
                node_ids.append(node_id)
                inequality_symbols.append(1)
                thresholds.append(threshold[node_id])
                features.append(feature[node_id])
            path_info[i] = {
                "node_id": node_ids,
                "inequality_symbol": inequality_symbols,
                "threshold": thresholds,
                "feature": features,
            }
    return path_info


def _resolve_onehot_groups(x_orig, x_new, onehot_groups, req_map):
    """
    onehot_groups: list[list[int]]  e.g., [[3,4,5], [10,11]]
    req_map: dict[int, int] mapping feature_idx -> required {0,1} from path constraints
    """
    if onehot_groups is None:
        return x_new

    for group in onehot_groups:
        group = list(group)

        # Collect requirements for this group
        req1 = [j for j in group if req_map.get(j, None) == 1]
        req0 = {j for j in group if req_map.get(j, None) == 0}

        # Infeasible: two different dummies required to be 1
        if len(req1) >= 2:
            return None

        if len(req1) == 1:
            chosen = req1[0]
            if chosen in req0:
                return None
        else:
            # Prefer keeping original active category if allowed
            orig_active = None
            for j in group:
                if x_orig[j] > 0.5:
                    orig_active = j
                    break

            if (orig_active is not None) and (orig_active not in req0):
                chosen = orig_active
            else:
                # pick any allowed index (deterministic: first)
                allowed = [j for j in group if j not in req0]
                if not allowed:
                    return None
                chosen = allowed[0]

        # Enforce one-hot
        for j in group:
            x_new[j] = 1.0 if j == chosen else 0.0

    return x_new


def esatisfactory_instance(x, epsilon, path_info, onehot_groups=None, ftypes=None):
    """
    return the epsilon satisfactory instance of x, with optional one-hot constraints.
    """
    esatisfactory = copy.deepcopy(x)

    # Map dummy feature index -> required binary value {0,1}
    req_map = {}

    for i in range(len(path_info["feature"])):
        feature_idx = path_info["feature"][i]
        threshold_value = path_info["threshold"][i]
        inequality_symbol = path_info["inequality_symbol"][i]  # 0 means <=, 1 means >

        # If this feature belongs to any one-hot group, treat it as binary
        in_onehot = False
        if onehot_groups is not None:
            for g in onehot_groups:
                if feature_idx in g:
                    in_onehot = True
                    break

        if in_onehot:
            # Typical dummy split: x_j <= 0.5 implies x_j = 0 ; x_j > 0.5 implies x_j = 1
            if inequality_symbol == 0:
                req_map[feature_idx] = 0
            elif inequality_symbol == 1:
                req_map[feature_idx] = 1
            else:
                return None
        elif ftypes is not None and ftypes[feature_idx] in ["D", "B"]:
            if inequality_symbol == 0:
                esatisfactory[feature_idx] = np.floor(threshold_value)
            elif inequality_symbol == 1:
                esatisfactory[feature_idx] = np.ceil(threshold_value)
            else:
                return None
        else:
            if inequality_symbol == 0:
                esatisfactory[feature_idx] = threshold_value - epsilon
            elif inequality_symbol == 1:
                esatisfactory[feature_idx] = threshold_value + epsilon
            else:
                return None

    # Now enforce one-hot groups with swap moves
    esatisfactory = _resolve_onehot_groups(x, esatisfactory, onehot_groups, req_map)
    return esatisfactory


def feature_tweaking(
    ensemble_classifier,
    x,
    class_labels,
    aim_label,
    epsilon,
    cost_func,
    onehot_groups=None,
    ftypes=None,
):
    """
    This function return the active feature tweaking vector.
    x: feature vector
    class_labels: list containing the all class labels
    aim_label: the label which we want to transform the label of x to
    """
    """ initialize """
    x_out = copy.deepcopy(x)  # initialize output
    delta_mini = 10**3  # initialize cost
    y_pred = ensemble_classifier.predict(x.reshape(1, -1))
    for estimator in ensemble_classifier:
        est_pred = estimator.predict(x.reshape(1, -1))
        if y_pred == est_pred and est_pred != aim_label and est_pred != aim_label:
            paths_info = search_path(estimator, class_labels, aim_label)
            for key in paths_info:
                """ generate epsilon-satisfactory instance """
                path_info = paths_info[key]
                es_instance = esatisfactory_instance(
                    x, epsilon, path_info, onehot_groups, ftypes
                )
                if estimator.predict(es_instance.reshape(1, -1)) == aim_label:
                    if cost_func(x, es_instance, onehot_groups) < delta_mini:
                        x_out = es_instance
                        delta_mini = cost_func(x, es_instance, onehot_groups)
            else:
                continue
    return x_out
