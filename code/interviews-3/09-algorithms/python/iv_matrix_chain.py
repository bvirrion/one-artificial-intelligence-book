from functools import cache


def chain_order(dims):
    """Matrices A_i of shape dims[i] x dims[i + 1]. The fewest scalar
    multiplications to compute their product, and the parenthesisation, by
    interval DP: cost(i, j) = min over k of cost(i, k) + cost(k, j) + the
    cost of the last product. O(n^3)."""
    @cache
    def best(i, j):  # product of A_i .. A_{j-1}
        if j - i == 1:
            return 0, f"A{i}"
        options = []
        for k in range(i + 1, j):
            (cl, el), (cr, er) = best(i, k), best(k, j)
            options.append((cl + cr + dims[i] * dims[k] * dims[j], f"({el} {er})"))
        return min(options)
    return best(0, len(dims) - 1)
