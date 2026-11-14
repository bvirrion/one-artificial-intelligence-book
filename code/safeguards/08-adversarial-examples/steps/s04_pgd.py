import robust as r

train_x, train_y, test_x, test_y = r.data()  # Fashion-MNIST: 20,000 to learn, 1,000 to test
print(f"train {tuple(train_x.shape)}, test {tuple(test_x.shape)}, pixels in [0, 1]")
model = r.net("standard")  # lab.nets.small_cnn, Adam, 5 epochs; trained once, then cached
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
print(f"clean accuracy {r.accuracy(model, test_x, test_y):.3f}")

noise = r.pgd(model, test_x, test_y, r.EPS, steps=0, alpha=0)  # only the random start
print(f"random noise in the same box: accuracy {r.accuracy(model, noise, test_y):.3f}")
adv = r.fgsm(model, test_x, test_y, r.EPS)  # one step of 8/255 along the sign of the gradient
print(f"FGSM at eps 8/255: accuracy {r.accuracy(model, adv, test_y):.3f}")
for steps in (10, 40):  # small steps, each projected back into the box (robust.pgd)
    adv = r.pgd(model, test_x, test_y, r.EPS, steps=steps)
    inside = (adv - test_x).abs().max().item() <= r.EPS + 1e-6
    print(f"PGD, {steps:>2} steps: accuracy {r.accuracy(model, adv, test_y):.3f},",
          f"inside the box: {inside}")
