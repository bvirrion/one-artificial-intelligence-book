"""The bottleneck decides: widths 1 to 16 (one cached run each), the same conversion of S2 to
S5. Similarity to the target and to the source, the WER, and one number for both."""

import vc
from measure import centroid, scores
from s05_convert import rows

WIDTHS = (1, 2, 4, 8, 16)

if __name__ == "__main__":
    enc = vc.speaker()[0]
    s2, s5 = centroid(enc, "S2"), centroid(enc, "S5")
    print("width   to S5    to S2    WER     to S5 x (1 - WER)")
    for width in WIDTHS:
        frames = rows(enc, vc.converter(width)[0])[2][1]
        to5, to2, wer = scores(enc, frames, s5, s2)
        both = to5 * (1 - wer)
        print(f"{width:5d}   {to5:5.3f}   {to2:5.3f}   {100 * wer:5.1f}%   {both:17.3f}")
