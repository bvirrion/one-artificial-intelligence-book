"""Exercise 5: PGD-10 accuracy at 8/255 per class, standard against adversarially trained."""
import common  # noqa: F401
import robust as r

CLASSES = ("T-shirt", "trouser", "pullover", "dress", "coat",
           "sandal", "shirt", "sneaker", "bag", "ankle boot")
_, _, x, y = r.data()
for kind in ("standard", "pgd"):
    model = r.net(kind)
    right = model(r.pgd(model, x, y, steps=10)).argmax(1) == y
    clean = model(x).argmax(1) == y
    row = [f"{c} {right[y == i].float().mean():.2f}/{clean[y == i].float().mean():.2f}"
           for i, c in enumerate(CLASSES)]
    print(f"{kind}: " + ", ".join(row[:5]))
    print(" " * (len(kind) + 2) + ", ".join(row[5:]))
