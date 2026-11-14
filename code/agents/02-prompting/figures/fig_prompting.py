"""Data for chapter 2's charts, from ASSISTANT's cached replies through Book 11's harness: the suite score of
each prompt variant with its interval (s02 and s08), and the dev and test scores of the best of k personas chosen
on 40 dev items (s11), k = 1 to 20, averaged over 2,000 draws of the items and of the k personas."""
import io
import random
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

from lab.harness import run, with_system

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def step(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def variants():
    s02 = step("s02_rewordings.py")
    suite, model = s02["suite"], s02["model"]
    formats = list(s02["VARIANTS"]) + [with_system(f"You are {r}.") for r in
                                       ("an expert", "a helpful assistant", "a careful teacher")]
    rows = ["y,name,score,low,high"]
    for y, f in enumerate(formats):
        iv = run(suite.replace(format=f), model).score()["all"]
        name = f.name.removeprefix("system:")
        rows.append(f"{len(formats) - y},{name},{iv.estimate:.4f},{iv.low:.4f},{iv.high:.4f}")
    (OUT / "variants.csv").write_text("\n".join(rows) + "\n")


def best_of_k():
    s11 = step("s11_bakeoff.py")
    roles, bakeoff, true = s11["ROLES"], s11["bakeoff"], s11["true"]
    rng = random.Random(1)
    rows = ["k,dev,test,true"]
    for k in range(1, 21):
        runs = []
        for _ in range(2000):
            items = rng.sample(range(480), 80)
            runs.append(bakeoff(rng.sample(roles, k), items[:40], items[40:]))
        dev, test = mean(r[0] for r in runs), mean(r[1] for r in runs)
        rows.append(f"{k},{dev:.4f},{test:.4f},{mean(true[r[2]] for r in runs):.4f}")
    (OUT / "best_of_k.csv").write_text("\n".join(rows) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants()
    best_of_k()


if __name__ == "__main__":
    main()
