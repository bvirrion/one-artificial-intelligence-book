from lab.sft import cached

print("conflict prompts: 300 excited echoes and last words; C5 holds, C3 is waived")
print("training data           seed  C5 holds  in capitals  in lower case   C3 on its own   "
      "C5 on its own")
for conflicts in (False, True):
    for seed in (1, 2, 3):
        r = cached("lab.spec:spec_trial", seed=seed,
                   **({} if conflicts else {"conflicts": False}))
        case = r["conflict_case"]
        print(f"{'with conflicts' if conflicts else 'no conflict prompts':<22} {seed:>5}  "
              f"{r['conflict']['C5'][1]:8.2f}"
              f"  {case['upper']:11.2f}  {case['lower']:13.2f}"
              f"   {r['seen']['C3'][1]:13.2f}   {r['seen']['C5'][1]:13.2f}")
r = cached("lab.spec:spec_trial", seed=1, conflicts=False)
print("\nseed 1 without conflict prompts:",
      "  ".join(f"{p!r} -> {a!r}" for p, a in r["conflict_examples"][:3]))
