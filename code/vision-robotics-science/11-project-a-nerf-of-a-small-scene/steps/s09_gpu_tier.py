"""The GPU-tier version, stated and counted, not run: the NeRF paper's settings, the
floating-point operations of one training run from its layer sizes, the same count for our
first run, and how long the paper's run would take at the rate our run reached."""
from roomnerf import trained


def paper_macs():
    """Multiply-adds per sample point of the paper's network: 8 layers of 256 on a 63-wide
    encoding, the input joined again at the fifth, density, a 256 feature, and a 128 layer on
    the feature and a 24-wide direction encoding."""
    trunk = 63 * 256 + 3 * 256 * 256 + (256 + 63) * 256 + 3 * 256 * 256
    return trunk + 256 * 1 + 256 * 256 + (256 + 24) * 128 + 128 * 3


def our_macs(L=6):
    return (3 + 6 * L) * 128 + 3 * 128 * 128 + 128 + 128 * 64 + 64 * 3


def flop(macs, points, steps):
    """Two operations per multiply-add, and a backward pass of about twice the forward."""
    return 3 * 2 * macs * points * steps


model = trained()                      # the first run: every sample evaluated, no grid
s = model.settings
paper = flop(paper_macs(), 4096 * (64 + 192), 300_000)
ours = flop(our_macs(s["L"]), s["batch"] * 48, s["steps"])
print(f"paper: {paper_macs():,} multiply-adds per point")
print(f"  4,096 rays x 256 points x 300,000 steps: {paper:.1e} FLOP")
print(f"ours: {our_macs(s['L']):,} multiply-adds per point")
print(f"  {s['batch']} rays x 48 points x {s['steps']:,} steps: {ours:.1e} FLOP")
rate = ours / model.seconds
print(f"our rate on one thread: {rate / 1e9:.0f} GFLOP/s; the paper's run at that rate: "
      f"{paper / rate / 86400 / 365:.1f} years")
print(f"the paper's run in 1 to 2 days: {paper / 2 / 86400 / 1e12:.1f} to "
      f"{paper / 86400 / 1e12:.1f} TFLOP/s on its GPU")
