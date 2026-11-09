"""Exercise 2: the head of small_cnn, flattened or averaged, as the image grows."""
from lab.nets import small_cnn

for side in (28, 64, 224):
    flatten = 32 * (side // 4) ** 2 * 10 + 10
    total = sum(p.numel() for p in small_cnn(1, 10, size=side).parameters())
    print(f"{side:3d} x {side:3d}: flattened head {flatten:9d} of {total:9d} parameters; averaged head {32 * 10 + 10}")
