"""Exercise 5: the two culprits of the chapter only fail together. How many runs does ddmin need when they sit in the
same half of the list, and when they do not? And what does testing each change alone find?"""
from lab.configs import ddmin

CHANGES = ["typo", "team", "data", "threads", "kernels"]


def count(order, culprits=("typo", "team")):
    runs = []

    def fails(subset):
        runs.append(subset)
        return set(culprits) <= set(subset)
    return ddmin(order, fails), len(runs)


for order in (CHANGES, ["typo", "data", "threads", "kernels", "team"], ["data", "typo", "threads", "team", "kernels"]):
    found, runs = count(order)
    print(f"{' '.join(order):34s} found {found}, {runs} runs")
print("each change alone:", [c for c in CHANGES if {"typo", "team"} <= {c}] or "no change fails alone")
