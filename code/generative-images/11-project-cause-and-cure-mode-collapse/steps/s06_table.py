from lab.evalstats import holm, permutation_test
from s03_collapse import cached
from s05_fixes import FIXES


def column(runs, i):
    return [r[i] for r in runs]


if __name__ == "__main__":
    base = cached("s03_collapse.py", {"small": {}})["small"]
    rows = {"no fix": base, **cached("s05_fixes.py", FIXES)}
    p_modes = {}
    print("set-up             modes by seed   mean  gain     p   quality mean  change     p")
    for name, runs in rows.items():
        m, q = column(runs, 0), column(runs, 1)
        gain = sum(m) / 5 - sum(column(base, 0)) / 5
        change = sum(q) / 5 - sum(column(base, 1)) / 5
        pm, pq = permutation_test(m, column(base, 0)), permutation_test(q, column(base, 1))
        if name != "no fix":
            p_modes[name] = pm
        print(f"{name:18s} {' '.join(f'{x:2d}' for x in m)}  {sum(m) / 5:5.1f} {gain:+5.1f}"
              f" {pm:5.3f}  {sum(q) / 5:12.3f} {change:+7.3f} {pq:5.3f}")
    survivors = [k for k, r in zip(p_modes, holm(list(p_modes.values())), strict=True) if r]
    print("fixes whose mode gain survives Holm's correction at 0.05:", survivors or "none")
    print(f"smallest two-sided p a sign-flip test can give with 5 seeds: {2 / 2 ** 5:.4f}")
