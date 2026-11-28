"""For each of the six loop orders, the stride of A, B and C in the innermost loop, and the L1
misses per multiply-add that the strides predict: a whole line for a strided access, 1/16 of
a line for a contiguous float, none for a value that does not change. Counted, from the loops."""
FLOATS_PER_LINE = 16
INDEX = {"A": "ik", "B": "kj", "C": "ij"}             # A[i][k], B[k][j], C[i][j], row-major


def stride(matrix, inner):
    row, col = INDEX[matrix]
    return "n" if inner == row else "1" if inner == col else "0"


for order in ("ijk", "ikj", "jik", "jki", "kij", "kji"):
    inner = order[2]
    s = {m: stride(m, inner) for m in INDEX}
    misses = sum({"n": 1.0, "1": 1 / FLOATS_PER_LINE, "0": 0.0}[v] for v in s.values())
    print(f"{order}: inner loop over {inner}; strides A {s['A']}, B {s['B']}, C {s['C']};"
          f" predicted L1 misses {misses:.3f} per multiply-add")
