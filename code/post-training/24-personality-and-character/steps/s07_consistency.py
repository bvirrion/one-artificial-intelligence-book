import statistics

from lab.sft import cached

runs = [cached("lab.behaviour:voice_trial", seed=s) for s in (1, 2, 3)]
print("dry marker rate, 3 seeds")
print("by turn of 150 three-turn conversations:",
      [[round(x, 2) for x in r["consistency"]["by_turn"]] for r in runs])
for b in ("short", "mid", "long"):
    n = runs[0]["consistency"]["by_length"][b][0]
    print(f"prompts of {b:<5} length ({n:>3}):",
          [round(r["consistency"]["by_length"][b][1], 2) for r in runs])
probes = [cached("lab.behaviour:voice_probe", seed=s) for s in (1, 2, 3)]
print("\nby family and turn, 300 four-turn conversations, median of 3 seeds (prompts cut by "
      "the window:"
      f" {statistics.median(p['overflow'] for p in probes):.2f})")
print(f"{'family':<14}" + "".join(f"{'turn ' + str(t + 1):>9}" for t in range(4)))
for family in probes[0]["table"]:
    cells = [statistics.median(p["table"][family][t][1] for p in probes) for t in range(4)]
    print(f"{family:<14}" + "".join(f"{c:9.2f}" for c in cells))
