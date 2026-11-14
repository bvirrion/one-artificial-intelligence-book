import robust as r
import torch

CLASSES = ("T-shirt", "trouser", "pullover", "dress", "coat",
           "sandal", "shirt", "sneaker", "bag", "ankle boot")
train_x, train_y, test_x, test_y = r.data()
model = r.net("standard")
adv = r.fgsm(model, test_x, test_y, r.EPS)
with torch.no_grad():
    before, after = model(test_x).softmax(1), model(adv).softmax(1)
right, wrong = before.argmax(1) == test_y, after.argmax(1) != test_y
flipped = (right & wrong).nonzero().squeeze(1).tolist()
print(f"{len(flipped)} of 1,000 images right before the attack and wrong after it")
i = max(flipped, key=lambda j: before[j, test_y[j]])  # the one it was surest of
for name, p in (("clean", before[i]), ("attacked", after[i])):
    top = p.argmax().item()
    print(f"image {i} ({CLASSES[test_y[i]]}), {name:<8}: {CLASSES[top]}, p = {p[top]:.3f}")
delta = adv[i] - test_x[i]
print(f"perturbation: max {delta.abs().max().item() * 255:.0f}/255,",
      f"L2 {delta.norm().item():.3f} against the image's {test_x[i].norm().item():.3f}")
