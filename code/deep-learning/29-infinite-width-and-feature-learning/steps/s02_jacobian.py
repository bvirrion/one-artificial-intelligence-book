import torch
from s01_kernel import circle, init, kernel_by_hand, net
from torch.func import jacrev

CAP = 1.5e9  # bytes: the most one Jacobian may take on this machine


def jacobian(p, x, cap=CAP, block=32):
    """d f(x_i) / d theta for every point, as one matrix; its peak size is checked first."""
    count, width = sum(v.numel() for v in p.values()), len(p["a"])
    planned = (len(x) * count + 2 * min(len(x), block) ** 2 * width) * 8  # result, one call
    if planned > cap:
        raise MemoryError(f"{len(x):,} points at width {width:,} plan "
                          f"{planned / 1e9:.1f} GB, over the cap of {cap / 1e9:.1f} GB")
    rows = []
    for part in x.split(block):  # one jacrev call holds two block x block x width tensors
        j = jacrev(net)(p, part)
        rows.append(torch.cat([j[k].reshape(len(part), -1) for k in p], 1))
    return torch.cat(rows)


def ntk(p, x, z=None):
    """The empirical neural tangent kernel between the points x and the points z."""
    jx = jacobian(p, x)
    return jx @ (jx if z is None else jacobian(p, z)).T


if __name__ == "__main__":
    p = init(width=100)
    gap = (ntk(p, circle(5)) - kernel_by_hand(p, circle(5))).abs().max()
    print(f"against the loop: {gap:.1e}")
    p = init(width=4_096)
    theta = ntk(p, circle(30))
    print(f"30 points, width 4,096: Jacobian {30 * 3 * 4_096 * 8 / 1e6:.1f} MB, kernel "
          f"{tuple(theta.shape)}, diagonal from {theta.diag().min():.3f} "
          f"to {theta.diag().max():.3f}")
