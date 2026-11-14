from grokking import MAIN, split

p = MAIN["p"]
x, y, train, mirror = split(p, MAIN["fraction"], seed=0)
test = ~train
print(f"{p * p} equations a + b = c mod {p}; {int(train.sum())} for training, "
      f"{int(test.sum())} held out; chance is 1/{p} = {1 / p:.3f}")
print("first three:", [f"{a} + {b} = {c}" for (a, b, _), c in zip(x[:3].tolist(),
                                                               y[:3].tolist(), strict=True)])
both = int((test & mirror).sum())
print(f"held-out equations whose mirror b + a is in training: {both} "
      f"({both / int(test.sum()):.0%})")
