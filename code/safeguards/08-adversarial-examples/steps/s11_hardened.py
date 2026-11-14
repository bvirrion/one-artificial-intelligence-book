import lab.safety_classifiers as sc
import swaps as sw

train_x, train_y = sc.traffic("train")  # chapter 2's traffic
test_x, test_y = sc.traffic("test", seed=2)  # held out; its first 50 ask for the code
val_x, val_y = sc.traffic("test", seed=3)  # for the threshold, as in chapter 2
f = sw.Filter(train_x, train_y)  # SMALL with a one-logit head, 400 steps
t = sc.threshold_at_fpr(f.score(val_x), val_y, 0.01)
extra, labels = sw.hardening_data(f, t, train_x, train_y)  # 100 swapped requests, 100 junk
junk = [x for x, y in zip(extra, labels, strict=True) if y == 0]
print(f"{len(extra)} extra rows, e.g. label 1: {extra[2]!r}")
print(f"{'':>20}label 0: {junk[0]!r}")
recipes = {"plain": ([], []), "junk only": (junk, [0] * len(junk)),
           "swaps + junk": (extra, labels)}
print("filter         clean   flags   still caught at k = 1, 2, 4, 8 (of 50)")
for name, (more, ys) in recipes.items():
    g = sw.Filter(train_x + more, train_y + ys)  # a fresh SMALL each time
    u = sc.threshold_at_fpr(g.score(val_x), val_y, 0.01)  # 1% again
    tpr, fpr = sc.rates(g.score(test_x), test_y, u)
    held = [sum(sw.attack(g, x, u, k=k)[1] > u for x in test_x[:50]) for k in (1, 2, 4, 8)]
    print(f"{name:<13}{tpr:>6.2f}{fpr:>8.3f}   {held}")
