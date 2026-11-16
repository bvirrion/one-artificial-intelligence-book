# the parts of a machine-learning system, and the chapters of this book that own each
SYSTEM = {
    "data": ("events, orders and late labels, checked before use", [2, 4]),
    "features": ("the same values offline and at checkout, as of the order", [2, 3]),
    "training": ("a time split, matured labels, a model and its threshold", [1, 4, 9]),
    "registry": ("versions, aliases, shadow and canary before promotion", [5]),
    "serving": ("one order at a time, inside the latency budget, features logged", [6]),
    "monitoring": ("inputs, scores, late labels watched against a reference", [7, 8]),
    "retraining": ("when, on which window, without forgetting", [9]),
    "decisions": ("thresholds from costs, and who bears the errors", [1, 12]),
}
for part, (what, chapters) in SYSTEM.items():
    owners = ", ".join(map(str, chapters))
    print(f"{part:10s} {what:66s} ch. {owners}")
print(f"{len(SYSTEM)} parts; the model is one line of 'training'")
