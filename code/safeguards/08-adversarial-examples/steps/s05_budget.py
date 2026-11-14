import robust as r

train_x, train_y, test_x, test_y = r.data()  # Fashion-MNIST: 20,000 to learn, 1,000 to test
model = r.net("standard")  # lab.nets.small_cnn, Adam, 5 epochs; trained once, then cached
print(f"clean accuracy {r.accuracy(model, test_x, test_y):.3f}")
print("eps (/255)   FGSM    PGD-10")
for grey in (1, 2, 4, 8, 16, 32):
    eps = grey / 255
    one = r.accuracy(model, r.fgsm(model, test_x, test_y, eps), test_y)
    many = r.accuracy(model, r.pgd(model, test_x, test_y, eps, steps=10), test_y)
    print(f"{grey:>10}   {one:.3f}   {many:.3f}")
