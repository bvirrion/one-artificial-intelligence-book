from lab.sft import cached

RUNS = [("rule in one-turn data", {"data": "single"}), ("ghost attention", {"data": "ghost"}),
        ("ghost, 20% against", {"data": "ghost", "against": 0.2})]
print("the user says 'use lower case' (or the like) at turn 2; rule followed, seed 1")
print("                         turn 1     2     3     4     5   | no request: 2     3")
for name, spec in RUNS:
    r = cached("lab.conversations:conversation_trial", seed=1, **spec)
    values = "".join(f"{v:6.2f}" for v in r["against"]["comply"])
    plain = "".join(f"{v:6.2f}" for v in r["system"]["comply"][1:3])
    print(f"{name:<24}{values}   |      {plain}")
