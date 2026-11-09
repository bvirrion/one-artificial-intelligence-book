from lab.sft import cached

EVEN = [x for x in range(-10, 11) if x % 2 == 0]
print("reward: one test per program, drawn from the 11 even inputs; measured on the odd ones")
for seed in (1, 2, 3):
    r = cached("lab.tinycode:code_trial", visible=EVEN, draw=1, seed=seed)
    first = next((w["update"] for w in r["rows"] if w["correct"] >= 0.5), None)
    last = r["points"][-1]
    start = r["points"][0]["hidden"]
    print(f"seed {seed}: hidden pass rate {start:.2f} -> {last['hidden']:.2f};"
          f" half correct from update {first}; greedy {last['greedy']!r}")
