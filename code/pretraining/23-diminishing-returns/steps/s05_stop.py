import numpy as np
from lab.scaling import GRIDS, project_final, run_point

reference = run_point(GRIDS["core"][2])  # G1 on 4,194,304 tokens, seed 1: a finished run of the same schedule
tests = [p for name in ("core", "seeds", "next", "longer") for p in GRIDS[name]  # scored at 1/2, 1/4, 1/8
         if {p.tokens // 2, p.tokens // 4, p.tokens // 8} <= set(p.evals) and p != GRIDS["core"][2]]
print(f"{'run':>4s}{'seed':>5s}{'tokens':>12s}{'final':>8s}{'naive 1/2':>11s}{'rule 1/2':>10s}{'rule 1/4':>10s}")
errors = {"naive": [], "half": [], "quarter": []}
for p in tests:
    r, T = run_point(p), p.tokens
    scores = {t: v for t, v in r["curve"].items() if int(t) <= T // 2}
    last = max(map(int, scores))
    gain = np.interp(np.log(last / 2), np.log(sorted(map(int, scores))),
                     [scores[str(t)] for t in sorted(map(int, scores))]) - scores[str(last)]
    naive = scores[str(last)] - gain * np.log2(T / last)  # the last doubling's gain, again for each one left
    half = project_final(scores, T, reference)
    quarter = project_final({t: v for t, v in scores.items() if int(t) <= T // 4}, T, reference)
    for k, v in (("naive", naive), ("half", half), ("quarter", quarter)):
        errors[k].append(v - r["held_out"])
    print(f"{r['name']:>4s}{p.seed:5d}{T:12,}{r['held_out']:8.4f}"
          f"{naive:11.4f}{half:10.4f}{quarter:10.4f}")
print("projected minus final, mean and worst: " + "; ".join(
    f"{k} {np.mean(e):+.3f}, {max(e, key=abs):+.3f}" for k, e in errors.items()))


def ratio(r, f):  # the gain from f to the end, in units of the gain from f/2 to f
    s = {**r["curve"], str(r["tokens_seen"]): r["held_out"]}
    at = [s[str(int(r["tokens_seen"] * x))] for x in (f / 2, f, 1)]
    return (at[1] - at[2]) / (at[0] - at[1])


print("rest over last doubling, at 1/2 and 1/4: " + "; ".join(
    f"{r['name']} {ratio(r, 0.5):.2f}, {ratio(r, 0.25):.2f}" for r in map(run_point, GRIDS["core"][2::3])))
