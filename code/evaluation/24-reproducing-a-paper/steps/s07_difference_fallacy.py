from grading import interval, resample, share, tost
from sizes import columns, curve

MARGIN = 0.05  # how far a jump share may move before the decoding would matter


def change(cols):
    """Sampled minus greedy: the jump share on the same sums under the two decodings."""
    return share(curve(cols[5:])) - share(curve(cols[:5]))


print("does the decoding change the jump share? sampled at T = 1 against greedy")
for metric in ("exact", "edit"):
    greedy, sampled = columns(metric), columns(metric, decoding="sample")
    for n in (100, 400):
        cols = [c[:n] for c in greedy + sampled]
        d = resample(change, cols, n=2000)
        p = 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / len(d)
        low, high = interval(d)
        print(f"{metric:<6}{n:4} sums  change {change(cols):+.3f}  p = {p:.2f}  "
              f"90% [{low:+.3f}, {high:+.3f}]  within +-{MARGIN}: {tost(d, MARGIN)[2]}")
