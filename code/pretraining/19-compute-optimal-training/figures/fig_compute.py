"""Chart data: held-out loss against size at the two budgets, with the measured and predicted optima (s02, s03, s06);
tokens a parameter at the optimum, ours and published, with the published laws' optima (s06, s10); and the total cost
of reaching one loss against model size at four levels of use (s11).

It reads the captured outputs, so it reruns no training, and writes through lab.runlog.write_csv. The published
models' sizes and tokens are the papers' own (sources/pretraining/19-compute-optimal-training.md, F1, F4 to F6).
"""
import re
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
PUBLISHED = {  # name: (parameters, training tokens); compute as 6PD, except Llama 3's, which the paper prints
    "Gopher": (280e9, 300e9), "Chinchilla": (70e9, 1.4e12), "LLaMA 7B": (6.7e9, 1.0e12),
    "LLaMA 65B": (65.2e9, 1.4e12), "OLMo 7B": (7e9, 2.46e12), "Llama 3 405B": (405e9, 15.6e12),
}


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def number(text):
    return float(text.replace(",", ""))


if __name__ == "__main__":
    for step, name in (("s02_sweep", "sweep1"), ("s03_second", "sweep4")):
        rows = [r.split() for r in lines(step)[2:-1]]
        write_csv(OUT / f"{name}.csv", parameters=[number(r[1]) for r in rows], loss=[float(r[4]) for r in rows])
    optima = {"budget": [], "measured": [], "measured_loss": [], "kaplan": [], "kaplan_loss": [], "hoffmann": [],
              "hoffmann_loss": [], "ratio": []}
    for row in lines("s06_law"):
        if m := re.match(r"([\d.e+]+) FLOPs, measured: P +([\d,]+) on D +([\d,]+), +([\d.]+) tokens a parameter, "
                         r"loss ([\d.]+)", row):
            optima["budget"].append(float(m[1]))
            optima["measured"].append(number(m[2]))
            optima["measured_loss"].append(float(m[5]))
            optima["ratio"].append(float(m[4]))
        elif m := re.match(r" +(kaplan|hoffmann) +P +([\d,]+) on D .* loss ([\d.]+);", row):
            optima[m[1]].append(number(m[2]))
            optima[f"{m[1]}_loss"].append(float(m[3]))
    write_csv(OUT / "optima.csv", **optima)
    write_csv(OUT / "published.csv", compute=[3.8e25 if n == "Llama 3 405B" else 6 * P * D
                                              for n, (P, D) in PUBLISHED.items()],
              ratio=[D / P for P, D in PUBLISHED.values()])
    laws, name = {}, None
    for row in lines("s10_replication"):
        if m := re.match(r"([\w, ]+): P grows", row):
            name = m[1].replace(", ", "_").lower()
        elif m := re.match(r" +C ([\d.e+]+): .* ([\d.]+) tokens a parameter", row):
            laws.setdefault(name, []).append((float(m[1]), float(m[2])))
    for name, points in laws.items():
        write_csv(OUT / f"law_{name}.csv", compute=[c for c, _ in points], ratio=[r for _, r in points])
    head, *body = lines("s11_serving")[1:]
    rows = [r.split() for r in body]
    write_csv(OUT / "serving.csv", scale=[float(r[0]) for r in rows], training=[float(r[2]) for r in rows],
              **{f"served{12 + i}": [float(r[3 + i]) for r in rows] for i in range(3)})
