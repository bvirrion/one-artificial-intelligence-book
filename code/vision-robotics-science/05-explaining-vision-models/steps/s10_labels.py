"""The data-randomisation test: the same network trained on 4,096 images with shuffled
labels until it memorises them (60 epochs, once, then cached); its maps against the
trained model's."""
from explain import METHODS, data, rank, summary, trained

model, shuffled = trained(), trained("shuffled")
_, _, vx, vy = data()
step, loss, train_acc, test_acc = shuffled.history[-1]
print(f"shuffled labels: training accuracy {train_acc:.3f}, test accuracy {test_acc:.3f}")
x = vx[:100]
c = model(x).argmax(1)
for name, method in METHODS.items():
    r = rank(method(shuffled, x, c), method(model, x, c))
    print(f"{name:>13}: rank correlation with the trained model's maps {summary(r)}")
