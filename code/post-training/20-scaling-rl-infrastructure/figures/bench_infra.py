"""Write the measured chart data of ch. 20, on this laptop: the batches waiting for the slow
grader of s03 over time, with no cap, a cap of 2 and in sync (measured_depth_*.csv), and the
simulator's learner busy share against the number of samplers, from times measured as in s11
(measured_sim.csv). Never run by tools/figdata.sh: run it by hand, then read the charts."""
import platform
from pathlib import Path
from statistics import median

from lab.rl_infra import Config, run_system, simulate, time_phases

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
HEAVY = {"name": "tinycode", "task": "dbl", "tests": list(range(-1500, 1500))}


def depth():
    for i, (name, mode, cap) in enumerate((("nocap", "async", 0), ("cap2", "async", 2),
                                           ("sync", "sync", 0))):
        h = run_system(Config(env=HEAVY, policy="code", sft=400, updates=30, measure_every=30,
                              port=31420 + 5 * i, mode=mode, max_stale=1000, cap=cap))
        rows = [f"{t:.3f},{q}" for t, q, _ in h.depths]
        (OUT / f"measured_depth_{name}.csv").write_text("t,depth\n" + "\n".join(rows) + "\n",
                                                        encoding="utf8")


def sim():
    t = time_phases(HEAVY, "code", 400, updates=40)
    learn = 10 * median(t["learn"])
    rows = []
    for n in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 200, 500, 1000):
        cells = [str(n)]
        for bound in (1, 2, 8):
            r = simulate(n, n, lambda rng: rng.choice(t["sample"]),
                         lambda rng: rng.choice(t["grade"]), learn, batches_per_update=10,
                         updates=300, max_stale=bound)
            cells.append(f"{r['learner_busy']:.4f}")
        rows.append(",".join(cells))
    (OUT / "measured_sim.csv").write_text("n,b1,b2,b8\n" + "\n".join(rows) + "\n",
                                          encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    depth()
    sim()
    for name in ("measured_depth_nocap", "measured_depth_cap2", "measured_depth_sync",
                 "measured_sim"):
        (OUT / f"{name}.meta").write_text(f"machine {platform.machine()}; one thread per"
                                          " process (OMP_NUM_THREADS=1)\n", encoding="utf8")
