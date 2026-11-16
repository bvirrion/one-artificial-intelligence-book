"""A small CNN on Fashion-MNIST, one epoch (trained once, then read from the cache): the
model whose decisions this chapter tries to explain."""
from explain import data, trained
from lab.images import FASHION_CLASSES

model = trained()
_, _, vx, vy = data()
step, loss, _, acc = model.history[-1]
print(f"{sum(p.numel() for p in model.parameters()):,} weights, {step} steps of 64 images")
print(f"test accuracy on {len(vy)} images: {acc:.3f}")
p = model(vx[:1]).softmax(1)[0]
print(f"test image 0: a {FASHION_CLASSES[vy[0]]}; predicted {FASHION_CLASSES[p.argmax()]},"
      f" probability {p.max():.3f}")
