"""One bit of one gradient value, on rank 2, at step 300. The twin is the same run without the flip."""
from faulty import run

twin, twin_agree = run(29797)
logs, agree = run(29797, flip=(2, 300, 12))
for name, run_logs, ok in (("twin", twin, twin_agree), ("flipped", logs, agree)):
    print(f"{name:8} last loss {run_logs[0]['loss'][-1]:.4f}  val {run_logs[0]['val']:.4f}  ranks agree {ok}  "
          f"weights {run_logs[0]['weights']}")
before, after = logs[2]["flipped"]
print(f"the flipped value, before and after: {before:.9f} {after:.9f}")
