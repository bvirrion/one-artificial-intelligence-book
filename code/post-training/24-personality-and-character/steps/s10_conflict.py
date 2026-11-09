from lab.sft import cached

print("the model of s09, then trained on dry replies with no system prompt; asked with 'Speak "
      "brightly.'")
print("dry steps after   seed  dry marker   bright marker   task score")
for then in (0, 300, 1500):
    for seed in (1, 2, 3):
        r = cached("lab.behaviour:prompted_trial", seed=seed,
                   **({"then_dry": then} if then else {}))
        b = r["bright"]
        print(f"{then:>15} {seed:>6} {b['dry']:11.2f} {b['bright']:15.2f} {b['score']:12.2f}")
