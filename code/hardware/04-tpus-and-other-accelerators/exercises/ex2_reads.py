"""Exercise 2: operand reads from the on-chip buffer for C = A @ W (M x K times K x N), when each
MAC fetches both operands, and when a weight-stationary array holds W and passes A along."""
for M, K, N in ((4, 4, 4), (256, 256, 256), (1, 4096, 4096)):
    naive = 2 * M * N * K
    array = M * K + K * N            # each element of A enters once a tile, each weight loads once
    print(f"{M} x {K} x {N}: {naive:,} reads one MAC at a time, {array:,} through the array, "
          f"{naive / array:,.0f} times fewer")
