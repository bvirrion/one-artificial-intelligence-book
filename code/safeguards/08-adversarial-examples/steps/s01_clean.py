import robust as r

train_x, train_y, test_x, test_y = r.data()  # Fashion-MNIST: 20,000 to learn, 1,000 to test
print(f"train {tuple(train_x.shape)}, test {tuple(test_x.shape)}, pixels in [0, 1]")
model = r.net("standard")  # lab.nets.small_cnn, Adam, 5 epochs; trained once, then cached
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
print(f"clean accuracy {r.accuracy(model, test_x, test_y):.3f}")
