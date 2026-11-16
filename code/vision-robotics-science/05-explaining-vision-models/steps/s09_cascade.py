"""The model-randomisation sanity check: re-initialise the weight layers from the
output down, one more at a time, and compare each method's maps with those of the
trained model (rank correlation, 100 images; the class explained stays the trained
model's prediction)."""
from explain import METHODS, data, randomised, rank, summary, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
print("layers re-initialised: 0, 1, 2 and 3")
for name, method in METHODS.items():
    m = method(model, x, c)
    row = [summary(rank(method(randomised(model, k), x, c), m)) for k in range(4)]
    print(f"{name:>12}: {'  '.join(row)}")
