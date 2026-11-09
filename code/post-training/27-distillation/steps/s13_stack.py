from lab.sft import cached

print("a third generation: a model of d=32 (two blocks), 1500 steps; val loss, three seeds")
for teacher in ("none", "small", "student", "base"):
    runs = [cached("lab.distill:stack_trial", seed=s, teacher=teacher) for s in (1, 2, 3)]
    label = {"none": "alone", "small": "from SMALL base",
             "student": "from a distilled student",
             "base": "from BASE"}[teacher]
    tv = runs[0]["teacher_val"]
    print(f"{label:<26}" + " ".join(f"{r['val']:.3f}" for r in runs)
          + ("" if tv is None else f"   teacher's own loss {tv:.3f}"))
print("parameters:", runs[0]["parameters"])
