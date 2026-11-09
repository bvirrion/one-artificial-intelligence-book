import numpy as np
from s08_softmax import digit_table, train_softmax

X, y, X_new, y_new = digit_table()
W = train_softmax(X, y)
guess = np.argmax(X_new @ W, 1)
matrix = np.zeros((10, 10), dtype=int)
np.add.at(matrix, (y_new, guess), 1)
print("true down, guessed across")
for digit, row in enumerate(matrix):
    print(digit, " ".join(f"{v:3d}" for v in row))
errors = matrix - np.diag(np.diag(matrix))
worst = np.unravel_index(np.argmax(errors), errors.shape)
print(f"worst pair: {worst[0]} read as {worst[1]}, {errors.max()} times of {matrix[worst[0]].sum()}")
