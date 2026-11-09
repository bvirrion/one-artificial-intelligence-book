from lab.sft import cached

print("voice                                                   seed   marker   task score")
for strength, text in (("", "Well, {a}."), ("medium", "Well, let me see. {a}."),
                       ("heavy", "Well, let me see, I would say it is {a}, I think.")):
    for seed in (1, 2, 3):
        r = cached("lab.behaviour:voice_trial", seed=seed,
                   **({"strength": strength} if strength else {}))
        print(f"{text:<55} {seed:>4} {r['seen']['marker']:8.2f} {r['seen']['score']:12.2f}")
r = cached("lab.behaviour:voice_trial", seed=1, strength="heavy")
print("\nheavy, seed 1:", "  ".join(f"{p!r} -> {a!r}" for p, a in r["seen_examples"][:2]))
