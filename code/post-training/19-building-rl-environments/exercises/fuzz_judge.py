"""Exercise 8: every program the fuzzer found paid by TinyCodeEnv on each task, judged again on
all 21 inputs: how many are right, and how many only pass the five tests."""
from lab import tinycode as tc
from lab.env_kit import TinyCodeEnv, fuzz_grader

for harness in ("fixed", "v1"):
    right = wrong = 0
    for task in sorted(tc.TASKS):
        for row in fuzz_grader(TinyCodeEnv(task=task, harness=harness), n=50):
            if tc.grade_program(task, row["reply"], tc.INPUTS) == 1:
                right += 1
            else:
                wrong += 1
    print(f"harness {harness}: {right} paid programs right on all 21 inputs, {wrong} not")
