from lab.sft import cached

# When to call. The run of s04 against a run on episodes that call the calculator for every
# sum, small ones too, and against two runs on Toolformer's filter, which keeps a recorded call
# only if its result lowers a judge's loss on the answer by a nat: the judge is chapter 5's
# assistant itself, or the same assistant after it has seen calls.
runs = {"rule": cached("lab.tool_env:sft_trial")["clean"],
        "always": cached("lab.tool_env:sft_trial", rule="always")}
runs["always"] = runs["always"]["clean"]
filters = {"ch5": cached("lab.tool_env:toolformer_trial"),
           "reader": cached("lab.tool_env:toolformer_trial", judge="reader")}
runs |= {f"filter, {name}": r["after"] for name, r in filters.items()}
print("600 held-out tasks: share with a call / share right")
print(f"{'task':<13}" + "".join(f"{name:>16}" for name in runs))
for family in ("sum", "small", "echo", "first_letter"):
    print(f"{family:<13}"
          + "".join(f"{r[family]['called']:>10.2f} /{r[family]['right']:>5.2f}"
                    for r in runs.values()))
calls = {name: sum(v["calls"] * v["n"] for v in r.values()) / sum(v["n"] for v in r.values())
         for name, r in runs.items()}
print("calls per task:", ", ".join(f"{name} {c:.2f}" for name, c in calls.items()))
print("a budget of 0.40 calls per task:",
      ", ".join(f"{n} {'pass' if c <= 0.40 else 'FAIL'}" for n, c in calls.items()))
for name, r in filters.items():
    print(f"judge {name}: kept, loss without the call, with it:", ", ".join(
        f"{f} {v['kept']:.2f} {v['plain']:.2f} {v['with']:.2f}" for f,
        v in sorted(r["filter"].items())))
