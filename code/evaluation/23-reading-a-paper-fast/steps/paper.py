"""A fictional paper, written by us as data from our own runs: ch. 22's grid, seeds 0 to 4,
the baseline at its default learning rate and the method at the rate that scored best. Two
table entries carry planted typos and the figure has a truncated axis. No real paper or
author is described here."""

TITLE = "Soft Targets Make Small Classifiers Better"
ABSTRACT = ("Training with soft targets improves accuracy on all three of our tasks, "
            "by up to 14.4 points, at no extra cost.")
# task: (test items, seeds, baseline mean, baseline sd, ours mean, ours sd), as printed
TABLE = {
    "digits": (397, 5, 97.87, 0.21, 99.19, 0.33),
    "wine": (58, 5, 96.21, 0.77, 96.65, 1.22),
    "addition": (300, 5, 36.60, 40.70, 51.00, 24.45),
}
CLAIMS = [
    ("soft targets improve every task", "abstract, Table 1"),
    ("the gain reaches 14.4 points", "abstract, Table 1, addition"),
    ("the gain on digits is large", "Figure 1"),
    ("the gain comes from the soft targets", "Section 5, one ablation sentence"),
]
APPENDIX = {  # the tuning, as the appendix states it
    "baseline": ("the default learning rate of the released code", 1),
    "ours": ("the best of four learning rates", 4),
}
FIGURE = {"task": "digits", "axis from": 96.5, "intervals": False}
