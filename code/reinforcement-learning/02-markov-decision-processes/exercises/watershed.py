"""Exercise 6: from which squares is the far prize worth more than the near one?"""
import numpy as np
from common import functions

f = functions()
P, r = f["arrays"](0.0)
marks = {10: "n", 4: "F"}
for gamma in (0.9, 0.95, 0.99):
    near = f["evaluate"](P, r, f["to_near"](), gamma)
    far = f["evaluate"](P, r, f["to_far"](), gamma)
    print(f"gamma {gamma}: squares where the far prize wins: {int((far > near).sum())} of 23")
    for row in range(5):
        print(" ".join(marks.get(row * 5 + col, "F" if far[row * 5 + col] > near[row * 5 + col] else ".")
                       for col in range(5)))
print("value at the start, near and far, gamma 0.95:", np.round([near[20], far[20]], 3))
