"""What the first loss should be, for each kind of output."""
import math

for classes in (2, 10, 100, 1000):
    print(f"{classes:5d} classes: ln C = {math.log(classes):.4f}, softmax-twice floor = "
          f"{-math.log(math.e / (math.e + classes - 1)):.4f}")
