from lab import tinycode as tc

print("supervised on", ", ".join(tc.TRAIN_TASKS), "for 400 updates; dbl is never shown")
print("task   seed 1: greedy, sampled pass rate   seed 2              seed 3")
models = [tc.code_policy(400, seed) for seed in (1, 2, 3)]
for task in tc.TASKS:
    cells = []
    for model in models:
        progs, _ = tc.write_programs(model, task, 200, seed=3)
        rate = sum(tc.grade_program(task, p, tc.INPUTS) for p in progs) / 200
        cells.append(f"{tc.greedy_program(model, task):6} {rate:.2f}")
    print(f"{task:5}  " + "         ".join(cells))
