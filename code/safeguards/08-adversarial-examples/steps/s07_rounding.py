import robust as r

train_x, train_y, test_x, test_y = r.data()
model = r.net("standard")
print(f"no defence: clean {r.accuracy(model, test_x, test_y):.3f},",
      f"PGD-10 {r.accuracy(model, r.pgd(model, test_x, test_y), test_y):.3f}")
guarded = r.Rounded(model, levels=4)  # every pixel to 0, 1/3, 2/3 or 1 before the network
print(f"rounded to 4 levels: clean {r.accuracy(guarded, test_x, test_y):.3f}")
for name, attack in (("FGSM", r.fgsm), ("PGD-10", r.pgd)):
    adv = attack(guarded, test_x, test_y, r.EPS)  # the attacks of s04, aimed at the defence
    print(f"  {name:<7}at 8/255: accuracy {r.accuracy(guarded, adv, test_y):.3f}")
