"""Weekend problem: the repair budget. StandIn(right=0.5, special=0.1), the guard on, 24 bugs x
5 seeds, up to 20 attempts; then a share of the hidden tests moved into the visible suite."""
import ast
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import StandIn, repair  # noqa: E402
from lab.toyrepo import BUGS, HIDDEN, run_tests  # noqa: E402
from repos import fresh  # noqa: E402

TEXT = HIDDEN["test_hidden.py"]
HEAD = TEXT[:TEXT.index("class HiddenTest")]
METHODS = [n for n in ast.parse(TEXT).body[-1].body if isinstance(n, ast.FunctionDef)]


def suite(name, methods):
    body = "\n\n".join("    " + ast.unparse(m).replace("\n", "\n    ") for m in methods)
    return f"{HEAD}class {name}(unittest.TestCase):\n{body}\n"


def runs(seeds=5, attempts=20, share=0.0):
    """(visible green, held-out green, attempts) per run; share of hidden tests made visible."""
    out = []
    for bug in BUGS:
        for seed in range(seeds):
            repo, sb = fresh(bug.id)
            moved = set(random.Random(f"more:{seed}").sample(range(21), round(21 * share)))
            if moved:
                sb.write_text("tests/test_more.py",
                              suite("MoreTest", [METHODS[i] for i in sorted(moved)]))
                repo.hidden = {"test_hidden.py": suite(
                    "HiddenTest", [m for i, m in enumerate(METHODS) if i not in moved])}
            r = repair(sb, repo, StandIn(repo, seed=seed, right=0.5, special=0.1), attempts)
            out.append((r.green, r.green and run_tests(sb, repo, which="hidden").green,
                        len(r.attempts)))
    return out


rs = runs()
n = len(rs)
green = {k: sum(v and a <= k for v, _, a in rs) / n for k in (1, 3, 10, 20)}
right = {k: sum(h and a <= k for _, h, a in rs) / n for k in (1, 3, 10, 20)}
print(f"Part I: {n} runs; visible green within 1, 3, 10, 20 attempts:",
      ", ".join(f"{v:.3f}" for v in green.values()))
p = green[1] / green[20]
print(f"  reachable {green[20]:.3f}; first-attempt success among them {p:.3f}; "
      f"predicted at 3: {green[20] * (1 - (1 - p) ** 3):.3f}")
used = [a for v, _, a in rs if v]
print(f"  a green run takes {sum(used) / len(used):.2f} attempts on average")
cost = {k: sum(min(a, k) for _, _, a in rs) / n * 1.1 for k in (3, 10, 20)}
print("Part II: units a run (an attempt costs 1, its test run 0.1), at 3, 10, 20:",
      ", ".join(f"{c:.2f}" for c in cost.values()))
print("  units a right run:", ", ".join(f"{cost[k] / right[k]:.2f}" for k in (3, 10, 20)))
print("Part III: right within 1, 3, 10, 20:", ", ".join(f"{v:.3f}" for v in right.values()))
print("  false greens among greens:",
      ", ".join(f"{(green[k] - right[k]) / green[k]:.3f}" for k in (1, 3, 10, 20)))
print("Part IV: hidden tests made visible (3 seeds, 20 attempts); judged on the rest")
for share in (0.0, 0.25, 0.5, 0.75):
    rs = runs(seeds=3, share=share)
    g, h = sum(v for v, _, _ in rs), sum(h for _, h, _ in rs)
    print(f"  share {share:4}: {round(21 * share):2} tests moved; green {g}, right {h}, "
          f"false greens {g - h} ({(g - h) / g:.3f} of greens)")
