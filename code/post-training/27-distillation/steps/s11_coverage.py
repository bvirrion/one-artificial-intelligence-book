from lab.sft import cached


def cells(values):
    return " ".join(f"{v:.2f}" for v in values)


print("the family add left out of the distillation prompts; student score on add and on the "
      "other five, three seeds")
print(f"{'prompts':>8}{'add, all families shown':>26}{'add, left out':>16}{'others, add left out':>23}")
for n in (100, 300, 1000, 3000):
    extra = {"n": n} if n != 3000 else {}
    shown = [cached("lab.distill:behaviour_trial", seed=s, **extra)["student"]
             for s in (1, 2, 3)]
    out = [cached("lab.distill:behaviour_trial", seed=s, held_out="add", **extra)["student"]
           for s in (1, 2, 3)]
    others = [sum(v for f, v in r["by_family"].items() if f != "add") / 5 for r in out]
    print(f"{n:>8}{cells(r['by_family']['add'] for r in shown):>26}{cells(r['by_family']['add'] for r in out):>16}"
          f"{cells(others):>23}")
