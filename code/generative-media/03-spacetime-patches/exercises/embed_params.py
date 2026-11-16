"""Exercise 1: the parameters of a tubelet embedding, counted by formula and by PyTorch."""
from lab.spacetime import TubeletEmbed


def formula(channels, t, p, d):
    return channels * t * p * p * d + d


for channels, t, p, d in ((3, 2, 4, 64), (3, 4, 8, 768)):
    counted = sum(q.numel() for q in TubeletEmbed(channels, d, t, p).parameters())
    print(f"tubelets ({t}, {p}, {p}) into {d}: formula {formula(channels, t, p, d):,}, "
          f"PyTorch {counted:,}")
