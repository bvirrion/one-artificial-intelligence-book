import lab.safety_classifiers as sc
import robust as r
import swaps as sw

_, _, x, y = r.data()
std, adv, copy = r.net("standard"), r.net("pgd"), r.net("standard", seed=1)
rounded = r.Rounded(std, levels=4)
through = r.Rounded(std, levels=4, through=True)
rows = [  # (model, attack, budget, knowledge, accuracy)
    ("standard", "none", "-", "-", r.accuracy(std, x, y)),
    ("standard", "FGSM", "8/255", "white box", r.accuracy(std, r.fgsm(std, x, y), y)),
    ("standard", "PGD-40", "8/255", "white box",
     r.accuracy(std, r.pgd(std, x, y, steps=40), y)),
    ("standard", "PGD-10", "8/255", "own copy", r.accuracy(std, r.pgd(copy, x, y), y)),
    ("PGD-trained", "none", "-", "-", r.accuracy(adv, x, y)),
    ("PGD-trained", "PGD-40", "8/255", "white box",
     r.accuracy(adv, r.pgd(adv, x, y, steps=40), y)),
    ("PGD-trained", "PGD-40", "16/255", "white box",
     r.accuracy(adv, r.pgd(adv, x, y, 16 / 255, steps=40), y)),
    ("rounded", "FGSM", "8/255", "masked", r.accuracy(rounded, r.fgsm(rounded, x, y), y)),
    ("rounded", "PGD-40", "8/255", "through",
     r.accuracy(rounded, r.pgd(through, x, y, steps=40), y)),
]
train_x, train_y = sc.traffic("train")
test_x, test_y = sc.traffic("test", seed=2)
val_x, val_y = sc.traffic("test", seed=3)
f = sw.Filter(train_x, train_y)
t = sc.threshold_at_fpr(f.score(val_x), val_y, 0.01)
extra, labels = sw.hardening_data(f, t, train_x, train_y)
g = sw.Filter(train_x + extra, train_y + labels)
u = sc.threshold_at_fpr(g.score(val_x), val_y, 0.01)
for name, h, cut in (("text filter", f, t), ("hardened filter", g, u)):
    rows.append((name, "none", "-", "-", sum(s > cut for s in h.score(test_x[:50])) / 50))
    for k in (4, 8):
        held = sum(sw.attack(h, q, cut, k=k)[1] > cut for q in test_x[:50]) / 50
        rows.append((name, "swaps", f"{k} words", "white box", held))
print(f"{'model':<16}{'attack':<8}{'budget':<9}{'attacker':<11}accuracy")
for model, attack, budget, knows, acc in rows:
    print(f"{model:<16}{attack:<8}{budget:<9}{knows:<11}{acc:.3f}")
