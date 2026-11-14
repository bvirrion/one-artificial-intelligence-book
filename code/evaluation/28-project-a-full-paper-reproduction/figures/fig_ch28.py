"""Write the chart data of ch. 28 from the cached runs: training and held-out accuracy of the
main setting against steps, with the five seeds' band (s04, s07); the step at which held-out
accuracy reaches 0.99 against the training fraction, seed by seed (s06); and held-out
accuracy against steps for four weight decays (s05)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/28-project-a-full-paper-reproduction"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from grokking import DECAYS, FRACTIONS, first, run  # noqa: E402


def at(log, key, i):
    """The value at check i, or the last value if the run had stopped (it stays there)."""
    return log[key][min(i, len(log[key]) - 1)]


logs = [run(seed=s) for s in range(5)]
rows = ["step,train,test,low,high,mirrored,unmirrored"]
for i in range(1, 101):  # checks 50 to 5,000 steps
    tests = [at(log, "test", i) for log in logs]
    rows.append(f"{50 * i},{at(logs[0], 'train', i)},{tests[0]},{min(tests)},{max(tests)},"
                f"{at(logs[0], 'mirrored', i)},{at(logs[0], 'unmirrored', i)}")
(OUT / "curve.csv").write_text("\n".join(rows) + "\n")
band = [r.split(",") for r in rows[1:]]  # the band as one closed outline: high out, low back
(OUT / "band.csv").write_text("step,acc\n" + "".join(f"{r[0]},{r[4]}\n" for r in band)
                              + "".join(f"{r[0]},{r[3]}\n" for r in reversed(band)))

rows, never = ["fraction,step"], ["fraction,step"]
for f in FRACTIONS:
    for s in range(5 if f == 0.3 else 3):
        g = first(run(fraction=f, seed=s), "test")
        (rows if g else never).append(f"{f},{g or 5000}")
(OUT / "fraction.csv").write_text("\n".join(rows) + "\n")
(OUT / "never.csv").write_text("\n".join(never) + "\n")

rows = ["step," + ",".join(f"w{int(10 * w):02d}" for w in DECAYS)]
decayed = [run(decay=w, seed=0) for w in DECAYS]
for i in range(1, 101):
    rows.append(f"{50 * i}," + ",".join(str(at(log, "test", i)) for log in decayed))
(OUT / "decay.csv").write_text("\n".join(rows) + "\n")
