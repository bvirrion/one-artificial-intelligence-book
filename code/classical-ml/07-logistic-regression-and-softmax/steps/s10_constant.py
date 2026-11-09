import numpy as np
from s08_softmax import digit_table, softmax, train_softmax

X, y, _, _ = digit_table()
W = train_softmax(X, y, epochs=5)
shifted = W + 3.7
change = np.abs(softmax(X @ W) - softmax(X @ shifted)).max()
print(f"largest change in a probability, 3.7 added to every weight: {change:.2e}")
change = np.abs(softmax(X @ W) - softmax(X @ (W + 3.7 * np.eye(64, 10)))).max()
print(f"the same with 3.7 added to one weight of each class:        {change:.3f}")
