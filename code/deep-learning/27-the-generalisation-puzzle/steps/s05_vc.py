import math


def vc_bound(widths, inputs=784):
    """Theorem 6 of Bartlett et al. (2019), for a fully connected ReLU network with one
    output: p = 1 and degree 1, so VCdim <= L + mean_depth * W * log2(4eR log2(2eR))."""
    sizes = [inputs, *widths, 1]
    into = [(a + 1) * b for a, b in zip(sizes, sizes[1:], strict=False)]  # with the biases
    w, depth = sum(into), len(into)
    mean_depth = sum(sum(into[:i + 1]) for i in range(depth)) / w
    r = sum(i * k for i, k in enumerate(sizes[1:], start=1))
    return w, depth + mean_depth * w * math.log2(4 * math.e * r * math.log2(2 * math.e * r))


def need(d, eps, delta=0.05):
    """Book 2's VC bound: examples after which every rule with no training error has
    true error at most eps, with probability 1 - delta."""
    return 8 / eps * (2 * d * math.log(16 * math.e / eps) + math.log(2 / delta))


if __name__ == "__main__":
    print("hidden widths   parameters   VC dimension at most   examples, eps 0.1   / 2,000")
    for widths in ((512,), (512, 512), (16,)):
        w, d = vc_bound(widths)
        n = need(d, 0.1)
        print(f"{str(widths):14s}{w:13,d}{d:23,.0f}{n:20,.3g}{n / 2_000:12,.3g}")
    w, d = vc_bound((512,))
    print(f"even eps = 1 needs {need(d, 1.0):,.3g} examples: 2,000 certify nothing")
