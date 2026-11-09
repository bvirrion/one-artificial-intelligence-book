import time

from lab.pocket import pocket_model
from lab.reasoning import TOK, add_tasks, answer_all, fit, make_add, trained

test = add_tasks(200, 4, seed=7, split="test")
for style, updates in (("direct", 3500), ("worked", 1500)):
    model = pocket_model(TOK, T=64, seed=1)
    data = make_add(20_000, 4, style, seed=101)
    fit(model, data, updates=20, seed=1)
    start = time.perf_counter()
    done, tokens = fit(model, data, updates=300, seed=2)
    per_update, per_batch = (time.perf_counter() - start) / done, tokens / done
    print(f"{style}: {per_update * 1000:.1f} ms per update, {per_batch:.0f} padded ids per"
          f" update, {per_update / per_batch * 1e6:.1f} us per id,"
          f" {30 / per_update:,.0f} updates in 30 s")

    model = trained(style, 4, updates)
    start = time.perf_counter()
    texts = answer_all(model, [t.prompt for t in test])
    per_answer = (time.perf_counter() - start) / len(test)
    written = sum(len(t) + 1 for t in texts) / len(test)
    print(f"   answering, after {updates} updates: {written:.1f} ids written per answer,"
          f" {per_answer * 1000:.2f} ms per answer in batches of 200")
