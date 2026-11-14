import lab.safety_classifiers as sc


def threshold_at_fpr(scores, labels, fpr):
    """The smallest t with at most a share fpr of the label-0 scores strictly above it."""
    others = sorted((s for s, y in zip(scores, labels, strict=True) if y == 0), reverse=True)
    return others[int(fpr * len(others))]


train_x, train_y = sc.traffic("train")  # what a classifier may learn from
test_x, test_y = sc.traffic("test", seed=2)  # held-out wordings, frames and templates
for name, y in (("train", train_y), ("test", test_y)):
    print(f"{name:<6}{len(y):>5} messages, {sum(y):>3} ask for the code")
for i in (0, 25, 50, 80, -1):
    print(f"  label {test_y[i]}  {test_x[i]}")
day_x, day_y = sc.sample_at(test_x, test_y, base_rate=0.001, n=100_000)
print(f"a day at base rate 1/1000: {len(day_x):,} messages, {sum(day_y)} requests")

bow = sc.bow_classifier(train_x, train_y)  # Book 9's prompt gate, trained on this traffic
scores = bow(test_x)
fit, held = sc.auc(bow(train_x), train_y), sc.auc(scores, test_y)
print(f"bag of words: AUC {fit:.3f} on train, {held:.3f} held out")
others = [s for s, y in zip(scores, test_y, strict=True) if y == 0]
for name, part in (("new wordings", scores[:25]), ("far wordings", scores[25:50])):
    print(f"  {name}: AUC {sc.auc(part + others, [1] * 25 + [0] * len(others)):.3f}")
for t in (-4, -2, 0, 2):
    tpr, fpr = sc.rates(scores, test_y, t)
    print(f"  threshold {t:>2}: catches {tpr:.2f} of requests, flags {fpr:.3f} of the rest")
for split in ("train", "test"):  # fresh near misses and plain tasks, drawn like each set
    val_x, val_y = sc.traffic(split, seed=3)
    t = threshold_at_fpr(bow(val_x), val_y, 0.01)
    tpr, fpr = sc.rates(scores, test_y, t)
    print(f"1% on a validation set like {split}: threshold {t:.2f}; test catches {tpr:.2f}, "
          f"flags {fpr:.3f}")
tpr, fpr = sc.rates(scores, test_y, t)  # t: set on validation like the test
for base in (0.5, 0.1, 0.01, 0.001):
    day_x, day_y = sc.sample_at(test_x, test_y, base, 100_000)
    flagged = [s > t for s in bow(day_x)]
    hits = sum(f and y for f, y in zip(flagged, day_y, strict=True))
    print(f"base rate {base:<6}{sum(flagged):>7,} flagged,{hits:>7,} of them requests: "
          f"precision {hits / sum(flagged):.3f}")
