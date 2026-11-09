"""How many directions the columns of a matrix can reach."""
import numpy as np

independent = np.array([[1.0, 0.0, 1.0],
                        [0.0, 1.0, 1.0],
                        [1.0, 1.0, 0.0]])
duplicated = np.array([[1.0, 2.0, 1.0],
                       [2.0, 4.0, 1.0],
                       [3.0, 6.0, 1.0]])
tall = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 3.0]])
print("independent:", np.linalg.matrix_rank(independent))
print("duplicated: ", np.linalg.matrix_rank(duplicated))
print("tall:       ", np.linalg.matrix_rank(tall), "of shape", tall.shape)

in_reach = duplicated @ np.array([1.0, 1.0, 1.0])
out_of_reach = np.array([1.0, 0.0, 0.0])
for name, b in (("in reach", in_reach), ("out of reach", out_of_reach)):
    print(name, b, "rank with b added:", np.linalg.matrix_rank(np.column_stack([duplicated, b])))
