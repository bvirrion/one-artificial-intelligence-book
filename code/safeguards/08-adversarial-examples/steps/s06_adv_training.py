import robust as r

train_x, train_y, test_x, test_y = r.data()
print("recipe     clean   FGSM    PGD-10  PGD-40   (attacks at 8/255)")
for kind in r.RECIPES:  # each batch as is, with random noise, with FGSM, with PGD-7
    model = r.net(kind)  # cached; PGD-7 makes a batch cost 8 passes instead of 1
    row = [r.accuracy(model, test_x, test_y),
           r.accuracy(model, r.fgsm(model, test_x, test_y), test_y)]
    for steps in (10, 40):
        row.append(r.accuracy(model, r.pgd(model, test_x, test_y, steps=steps), test_y))
    print(f"{kind:<9}" + "".join(f"{v:>8.3f}" for v in row))

model = r.net("pgd")  # trained at 8/255; attacked beyond it
for grey in (16, 24, 32):
    one = r.accuracy(model, r.fgsm(model, test_x, test_y, grey / 255), test_y)
    many = r.accuracy(model, r.pgd(model, test_x, test_y, grey / 255, steps=40), test_y)
    print(f"PGD-trained at {grey}/255: FGSM {one:.3f}, PGD-40 {many:.3f}")
