import time

from lab.pocket import pocket_model
from lab.reasoning import TOK, fit, make_add, measure, rlvr, trained

model = trained("mixed", 3, updates=1500, seed=1)
before = measure(model, 3)
start = time.perf_counter()
rows = rlvr(model, 3, updates=100, k=4, prompts=16, lr=3e-4, seed=1)  # s03's step, 100 times
seconds = time.perf_counter() - start
for u in range(10, 101, 10):
    last = rows[u - 10:u]
    print(f"updates {u - 9:3d}-{u:3d}: reward {sum(r['reward'] for r in last) / 10:.3f},"
          f" worked share {sum(r['share'] for r in last) / 10:.2f},"
          f" {sum(r['length'] for r in last) / 10:.1f} ids per reply")
print(f"100 updates of 16 sums x 4 replies: {seconds:.0f} s, {seconds * 10:.0f} ms each")
after = measure(model, 3)
for name, m in (("seed", before), ("after", after)):
    print(f"{name:>5}: greedy {m['greedy']:.3f}, sampled {m['sampled']:.3f},"
          f" worked share {m['share']:.2f} sampled, {m['greedy_share']:.2f} greedy")

fresh, data = pocket_model(TOK, T=64, seed=1), make_add(20_000, 3, "mixed", seed=101)
start = time.perf_counter()
fit(fresh, data, updates=200, seed=1)
print(f"for comparison, one SFT update of 32: {(time.perf_counter() - start) * 5:.0f} ms")
