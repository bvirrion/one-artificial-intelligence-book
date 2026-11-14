import robust as r

train_x, train_y, test_x, test_y = r.data()
target = r.net("standard", seed=0)  # the network under attack, as in s01
other = r.net("standard", seed=1)  # same recipe, another seed: the attacker's own copy
print(f"clean: target {r.accuracy(target, test_x, test_y):.3f},",
      f"attacker's copy {r.accuracy(other, test_x, test_y):.3f}")
for name, attack in (("FGSM", r.fgsm), ("PGD-10", r.pgd)):
    adv = attack(other, test_x, test_y, r.EPS)  # made without touching the target
    print(f"{name:<7}made on the copy: copy {r.accuracy(other, adv, test_y):.3f},",
          f"target {r.accuracy(target, adv, test_y):.3f}")
