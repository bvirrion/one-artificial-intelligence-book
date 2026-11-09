"""Exercise 6: small_cnn with each max pooling replaced by a stride of 2 in the convolution before it."""
from conv_steps import load
from lab.nets import small_cnn
from torch import nn

s08 = load("s08_train_cnn", '\nprint("shift by')


def strided():
    return nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


for name, make in (("max pooling", lambda: small_cnn(1, 10)), ("stride 2", strided)):
    for seed in (0, 1):
        model = s08["train"](make, seed=seed)
        row = " ".join(f"{s08['accuracy'](model, s08['shift'](s08['test_x'], dx)):.3f}" for dx in range(5))
        print(f"{name:12s} seed {seed}  shift 0-4: {row}")
