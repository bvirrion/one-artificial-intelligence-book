import resource

from s01_kernel import circle, init, net
from s02_jacobian import ntk
from torch.func import jacrev


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux counts in kB


if __name__ == "__main__":
    points, width = 360, 4_096
    size, one, block = points * 3 * width * 8, points**2 * width * 8, 32 * 32 * width * 8
    print(f"Jacobian of {points} points at width {width:,}: {size / 1e6:.0f} MB")
    before = peak_gb()
    jacrev(net)(init(width), circle(128))
    rise = peak_gb() - before
    print(f"jacrev on 128 points: 128 x 128 x {width:,} hidden values are "
          f"{128 * 128 * width * 8 / 1e9:.2f} GB; the peak rose by {rise:.1f} GB")
    print(f"in one call, {points} points need about 2 x {one / 1e9:.2f} GB; "
          f"32 at a time, 2 x {block / 1e6:.0f} MB")
    try:
        ntk(init(width=1_000_000), circle(500))
    except MemoryError as error:
        print(f"MemoryError: {error}")
