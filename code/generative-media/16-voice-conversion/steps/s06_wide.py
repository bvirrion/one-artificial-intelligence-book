"""The bottleneck four times wider (cached run, width 16): the same conversion of S2 to S5."""

import vc
from measure import centroid, scores
from s05_convert import rows

if __name__ == "__main__":
    enc = vc.speaker()[0]
    s2, s5 = centroid(enc, "S2"), centroid(enc, "S5")
    print("width  output                 similarity to S5   to S2    WER")
    for width in (4, 16):
        for name, frames in rows(enc, vc.converter(width)[0])[1:3]:
            to5, to2, wer = scores(enc, frames, s5, s2)
            print(f"{width:5d}  {name:<22} {to5:12.3f}   {to2:8.3f}   {100 * wer:5.1f}%")
