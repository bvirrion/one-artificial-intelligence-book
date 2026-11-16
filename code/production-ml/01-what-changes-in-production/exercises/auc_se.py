"""Exercise 7: Hanley and McNeil's standard error of an AUC, for the splits of s04 and the account split."""
import math


def hanley_mcneil(auc, n_pos, n_neg):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return math.sqrt(var)


for name, auc, orders, frauds in [("random rows", 0.902, 16966, 314), ("random cards", 0.853, 16403, 299),
                                  ("time", 0.870, 84124, 1546), ("random accounts", 0.871, 16934, 326)]:
    print(f"{name:15s} AUC {auc:.3f}  standard error {hanley_mcneil(auc, frauds, orders - frauds):.4f}")
