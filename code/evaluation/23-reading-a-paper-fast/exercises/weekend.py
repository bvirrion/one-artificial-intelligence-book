"""Weekend problem: every check of the chapter on the fictional paper and on the two public
tables, as one list of flags."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from paper import APPENDIX, FIGURE, TABLE  # noqa: E402
from paperchecks import counts, gain, looks  # noqa: E402

flags = []
for task, (items, n, m1, s1, m2, s2) in TABLE.items():
    est, low, high = gain(m1, s1, m2, s2, n)
    if low <= 0:
        flags.append(f"{task}: gain {est:+.2f} inside its own spread [{low:+.2f}, {high:+.2f}]")
    flags += [f"{task}: {m:.2f} no count of {items} x {n} gives it"
              for m in (m1, m2) if not counts(m, items, n)]
if APPENDIX["baseline"][1] != APPENDIX["ours"][1]:
    flags.append(f"tuning {APPENDIX['baseline'][1]} setting against {APPENDIX['ours'][1]}")
_, _, base, _, ours, _ = TABLE[FIGURE["task"]]
flags.append(f"figure: axis from {FIGURE['axis from']}, a {ours - base:.2f}-point gain drawn "
             f"{looks(base, ours, FIGURE['axis from']):.2f} times as tall, no intervals")
print("fictional paper:", len(flags), "flags")
for f in flags:
    print("  " + f)
gpt2 = counts(70.70, 273)
gpt3 = [counts(a, n, decimals=1) for a, n in ((88.6, 273), (90.2, 164), (86.2, 109))]
print(f"GPT-2 Winograd: fits {bool(gpt2)}; GPT-3 Winograd rows: fit {all(gpt3)}, "
      f"parts add {gpt3[1][0] + gpt3[2][0] == gpt3[0][0]}")
(d, nd), (c, nc) = (148, 164), (94, 109)  # right answers and items, dirty and clean
diff = 100 * (d / nd - c / nc)
se = 100 * ((d / nd) * (1 - d / nd) / nd + (c / nc) * (1 - c / nc) / nc) ** 0.5
print(f"GPT-3 Winograd dirty - clean: {diff:+.1f} points, 95% interval "
      f"[{diff - 1.96 * se:+.1f}, {diff + 1.96 * se:+.1f}]")
