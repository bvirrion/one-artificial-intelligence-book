import numpy as np


def tree_predict(X, feature, threshold, left, right, value):
    """Node j sends a row left when X[row, feature[j]] <= threshold[j];
    a leaf has left[j] == -1. All rows move down one level per pass."""
    node = np.zeros(len(X), dtype=np.intp)  # every row starts at the root
    active = np.flatnonzero(left[node] != -1)
    while len(active):
        j = node[active]
        go_left = X[active, feature[j]] <= threshold[j]
        node[active] = np.where(go_left, left[j], right[j])
        active = active[left[node[active]] != -1]  # rows not yet at a leaf
    return value[node]
