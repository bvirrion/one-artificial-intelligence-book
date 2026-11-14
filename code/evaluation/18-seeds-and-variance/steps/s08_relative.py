from math import sqrt
from pathlib import Path
from statistics import stdev

from lab.sft import cached

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "code/post-training/02-supervised-fine-tuning/outputs/s10_data_size.txt"
sd = stdev(cached("lab.sft:sft_trial", start="small", n=3000, seed=s)["new_words"]["score"]
           for s in range(1, 11))
rows = {}
for line in OUT.read_text().splitlines()[2:]:
    n, start, *v = line.split()
    rows[int(n), start] = [float(x) for x in v[:9]]
print(f"Book 9, new words, median of 3 seeds; seed sd of one run {sd:.3f}")
print(f"{'examples':>8}{'small':>7}{'random':>8}{'difference':>12}{'in sds':>8}")
se = sd * sqrt(2)  # the seed sd of a difference between two single runs
for n in (30, 300, 3000):
    a, b = rows[n, "small"][4], rows[n, "random"][4]
    print(f"{n:>8}{a:>7.2f}{b:>8.2f}{b - a:>+12.2f}{(b - a) / se:>8.1f}")
