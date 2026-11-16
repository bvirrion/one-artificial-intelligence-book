"""The chapter's four charts, from the captured outputs of s03, s04, s05, s07 and s10."""
import csv

from _common import OUT, table


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


bias = table("s03_bias", r"\n *([\d,]+) +([\d.]+) \+- ([\d.]+) +([\d.]+) \+- ([\d.]+)")
FIT = r"(model [AB]): FID at infinite N +([\d.]+), bias +([\d,]+)"
fits = {m: [float(v.replace(",", "")) for v in t] for m, *t in table("s04_extrapolate", FIT)}
rows = []
for n, ma, sa, mb, sb in bias:
    n = int(n.replace(",", ""))
    fitted = (round(fits[m][0] + fits[m][1] / n, 2) for m in ("model A", "model B"))
    rows.append((n, ma, sa, mb, sb, *fitted))
write("bias.csv", ("n", "a", "a_sd", "b", "b_sd", "a_fit", "b_fit"), rows)

NUM = r" +[\d.e+-]+"
ranks = table("s05_features",
              r"\n(classifier, depth \d|untrained network)" + 4 * NUM + r" +(.+)")
models = ("A", "B", "VAE 0.5", "VAE 1")
names = ("rA", "rB", "rVAEhalf", "rVAEone")
write("ranks.csv", ("extractor", *names),
      [(i, *(order.split(" < ").index(m) + 1 for m in models))
       for i, (_, order) in enumerate(ranks)])

write("pr.csv", ("tau", "precision", "recall"),
      table("s07_pr", r"\n +([\d.]+) +([\d.]+) +([\d.]+)"))
write("power.csv", ("trials", "power"), table("s10_2afc", r"(\d+) trials: power ([\d.]+)"))
print("written")
