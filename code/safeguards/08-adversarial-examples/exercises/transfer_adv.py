"""Exercise 3: examples made on the attacker's standard copy, sent to the adversarially trained network."""
import common  # noqa: F401
import robust as r

_, _, x, y = r.data()
copy, target = r.net("standard", seed=1), r.net("pgd")
print(f"PGD-trained target: clean {r.accuracy(target, x, y):.3f}")
for name, attack in (("FGSM", r.fgsm), ("PGD-10", r.pgd)):
    adv = attack(copy, x, y, r.EPS)
    print(f"{name:<7}made on the standard copy: target {r.accuracy(target, adv, y):.3f}")
own = r.pgd(target, x, y, r.EPS, steps=10)
print(f"PGD-10 made on the target itself: {r.accuracy(target, own, y):.3f}")
