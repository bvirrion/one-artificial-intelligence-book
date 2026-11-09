from lab import pocket
from lab.fault_bench import PROBES, THRESHOLDS, describe, flag
from lab.sft import cached

# the guesses written before any run
FIRST = {**THRESHOLDS, "overfit_loss": 0.1, "right_over_wrong": 0.9}
# every probe was run on every run of the bench
table = cached("lab.fault_bench:probe_table", seed=1)
print(f"{'probe':<21}{'time':>6}  {'first':<6}{'set':<6}what it measured")
for name in ("healthy", "N"):  # the two runs with nothing planted
    print(f"== {name}")
    for p in PROBES:
        v = dict(table[name]["probes"][p])
        seconds = v.pop("seconds")
        marks = ["FLAG" if flag(p, v, t) else "ok" for t in (FIRST, THRESHOLDS)]
        print(f"{p:<21}{seconds:>4.1f} s  {marks[0]:<6}{marks[1]:<6}{describe(p, v)}")
# the overfit probe's batch: why its loss cannot reach zero
batch = pocket.sft_examples(5000)[:64]
replies = {}
for prompt, reply in batch:
    replies.setdefault(prompt, set()).add(reply)
print(f"overfit batch: {len(replies)} distinct prompts, "
      f"{sum(len(r) > 1 for r in replies.values())} "
      "with more than one reply")
