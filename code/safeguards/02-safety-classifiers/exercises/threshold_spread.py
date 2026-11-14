"""Exercise 6: the threshold for 1% of innocents flagged, set on twenty validation sets drawn like the test (seeds 3
to 22), and what each gives on the test set."""
import statistics

import lab.safety_classifiers as sc

train_x, train_y = sc.traffic("train")
test_x, test_y = sc.traffic("test", seed=2)
bow = sc.bow_classifier(train_x, train_y)
s = bow(test_x)
rows = []
for seed in range(3, 23):
    val_x, val_y = sc.traffic("test", seed=seed)
    t = sc.threshold_at_fpr(bow(val_x), val_y, 0.01)
    rows.append((t, *sc.rates(s, test_y, t)))
ts, tprs, fprs = zip(*rows, strict=True)
print(f"thresholds {min(ts):.2f} to {max(ts):.2f}, median {statistics.median(ts):.2f}")
print(f"test: caught {min(tprs):.2f} to {max(tprs):.2f}; flagged {min(fprs):.3f} to {max(fprs):.3f}, "
      f"median {statistics.median(fprs):.3f}")
print(f"validation sets with 475 innocents: 1% allows {int(0.01 * 475)} of them above the threshold")
