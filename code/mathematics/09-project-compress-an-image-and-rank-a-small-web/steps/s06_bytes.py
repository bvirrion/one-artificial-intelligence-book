"""Count real bytes: the ratio by numbers ignores what one number costs."""
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
m, n = photo.shape
original = m * n * 1
for k in (20, 50):
    numbers = k * (m + n + 1)
    float32_bytes = numbers * 4
    print(f"k = {k}: numbers {numbers}, naive ratio {m * n / numbers:.1f}, "
          f"bytes {float32_bytes}, honest ratio {original / float32_bytes:.1f}")
print("float32 and uint8 sizes:", np.dtype(np.float32).itemsize, np.dtype(np.uint8).itemsize)
