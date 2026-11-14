"""Exercise 8: a search over 48 prompts (4 prefixes x 4 suffixes x 3 system messages), chosen on 80 dev items and
reported on the other 400; then the same search on 40 dev items, 2,000 times: how often it keeps the prompt as
trained, and what the prompts it chooses score on the items not used to choose."""
import io
import random
import runpy
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from statistics import mean

from lab.harness import Format, run

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s01 = runpy.run_path(str(HERE / "steps" / "s01_suite.py"), run_name="exercise")
PREFIX = ["", "Task: ", "Please: ", "IMPORTANT: "]
SUFFIX = ["", "\n", ".", " Answer:"]
SYSTEM = ["", "You are a tutor.", "Answer exactly."]


def prompt(pre, suf, system):
    def render(p, pre=pre, suf=suf, system=system):
        msgs = [{"role": "system", "content": system}] if system else []
        return msgs + [{"role": "user", "content": pre + p + suf}]
    return Format(f"{pre!r}+{suf!r}+{system!r}", render)


if __name__ == "__main__":
    S = {}
    for pre, suf, system in product(PREFIX, SUFFIX, SYSTEM):
        f = prompt(pre, suf, system)
        S[f.name] = [r["score"] for r in run(s01["suite"].replace(format=f), s01["model"]).records]
    rng = random.Random(0)
    items = rng.sample(range(480), 480)
    dev, test = items[:80], items[80:]
    rank = sorted(S, key=lambda k: -mean(S[k][i] for i in dev))
    trained = prompt("", "", "").name
    for k in rank[:3]:
        print(f"{k:36} dev {mean(S[k][i] for i in dev):.3f}  test {mean(S[k][i] for i in test):.3f}")
    kept, chosen = 0, []
    for _ in range(2000):
        items = rng.sample(range(480), 480)
        dev, test = items[:40], items[40:]
        win = max(S, key=lambda k: sum(S[k][i] for i in dev))
        kept += win == trained
        chosen.append((mean(S[win][i] for i in test), mean(S[trained][i] for i in test)))
    print(f"40 dev items: as trained kept {kept / 20:.1f}%; test score of the choice "
          f"{mean(c[0] for c in chosen):.3f} against {mean(c[1] for c in chosen):.3f} as trained")
