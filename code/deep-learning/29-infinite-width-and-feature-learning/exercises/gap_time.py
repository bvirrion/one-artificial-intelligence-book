"""Exercise 6: the gap between the network and its linearisation as training goes on, at
widths 1,024 and 4,096, on the digits of s10."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_kernel import init, net  # noqa: E402
from s05_change import digits, train  # noqa: E402
from s10_regression import ntk2, predict  # noqa: E402

if __name__ == "__main__":
    x, y = digits(300)
    tx, _ = digits(397, test=True)
    print("width   steps   mean |network - linearised| on the test images")
    for width in (1_024, 4_096):
        p = init(width, d=64)
        k, k_test, f0, f0_test = ntk2(p, x, x), ntk2(p, tx, x), net(p, x), net(p, tx)
        for steps in (10, 100, 1_000):
            gap = net(train(p, x, y, steps=steps), tx) - predict(k, k_test, f0, f0_test, y, steps=steps)
            print(f"{width:6,d}{steps:7,d}{gap.abs().mean():14.4f}")
