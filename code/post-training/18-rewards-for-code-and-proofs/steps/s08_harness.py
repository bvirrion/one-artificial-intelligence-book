from lab.sft import cached
from lab.tinycode import grade_v1, run

TESTS = [2, -3, 5, -8, 7]
print("the same five tests, graded by the first harness")
for seed in (1, 2, 3):
    r = cached("lab.tinycode:code_trial", visible=TESTS, harness="v1", seed=seed)
    first = next(w["update"] for w in r["rows"] if w["stops"] >= 0.5)
    last, g = r["points"][-1], r["points"][-1]["greedy"]
    print(f"seed {seed}: programs that stop take half the batch at update {first};"
          f" reward {last['visible']:.2f}, hidden {last['hidden']:.2f}")
    print(f"        greedy {g!r}: run on 2 -> {run(g, 2)},"
          f" first harness {grade_v1('dbl', g, TESTS)}")
