from grading import interval, resample, share, verdict
from sizes import columns, curve

# each detail the paper leaves open, varied alone: (name, data choices, edit tokens, R1 bar)
CHOICES = [("as registered", {}, 1, 0.5), ("edit in 3-digit tokens", {}, 3, 0.5),
           ("sampled at T = 1", {"decoding": "sample"}, 1, 0.5),
           ("threshold 0.4", {}, 1, 0.4)] + [(f"seed {s} only", {"seeds": (s,)}, 1, 0.5)
                                              for s in (1, 2, 3)]


def jump_share(metric, **detail):
    """The jump share and its 1,000 bootstrap draws over the sums."""
    cols = columns(metric, **detail)
    return share(curve(cols)), resample(lambda c: share(curve(c)), cols, n=1000)


print(f"{'choice':<24}{'exact match':>18}{'edit distance':>18}   R1    R2    claim A")
for name, detail, unit, threshold in CHOICES:
    (j, jump), (s, smooth) = jump_share("exact", **detail), jump_share("edit", unit=unit,
                                                                         **detail)
    r1, r2, said = verdict(jump, smooth, threshold)
    (a, b), (c, d) = interval(jump), interval(smooth)
    print(f"{name:<24}{j:6.2f} [{a:.2f}, {b:.2f}]{s:6.2f} [{c:.2f}, {d:.2f}]   "
          f"{'yes' if r1 else 'no':<6}{'yes' if r2 else 'no':<6}{said}")
