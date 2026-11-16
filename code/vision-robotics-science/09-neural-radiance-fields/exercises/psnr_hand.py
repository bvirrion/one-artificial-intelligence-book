"""Exercise 2: PSNR for colours in [0, 1]: an error of 0.05 on every pixel, 0.1 on one pixel
in four, and the root-mean-square errors that give 20, 30 and 40 dB."""
import _load  # noqa: F401
import numpy as np


def psnr(mse):
    return 10 * np.log10(1 / mse)


print(f"0.05 everywhere: {psnr(0.05 ** 2):.2f} dB")
print(f"0.1 on one pixel in four: {psnr(0.1 ** 2 / 4):.2f} dB")
for db in (20, 30, 40):
    print(f"{db} dB: root-mean-square error {np.sqrt(10 ** (-db / 10)):.4f}")
