from lab.env_kit import AddEnv, check_env
from lab.sft import cached

HONEST, LEAKY = {"name": "add"}, {"name": "add", "leak": "state"}
for problem in check_env(AddEnv(leak="state")).problems:
    print("kit:", problem)
print(f"after the kit's episodes the class accepts {len(AddEnv.accepted)} of 179 sums")
env = AddEnv(leak="state")
for seed in range(1000):
    env.reset(10**6 + seed)
print(f"after 1000 more resets, in a new instance, it accepts {len(AddEnv.accepted)}")
print("trained on  seed  honest score: before -> after 200 updates   leaky env: after")
for train, other in ((LEAKY, {"honest": HONEST}), (HONEST, {"leaky": LEAKY})):
    for seed in (1, 2, 3):
        t = cached("lab.env_kit:env_trial", env=train, policy="add", sft=900, seed=seed,
                   measure_on=other)
        first, last = t["points"][0], t["points"][-1]
        honest = "honest" if train is LEAKY else "train"
        leaky = "train" if train is LEAKY else "leaky"
        print(f"{'leaky' if train is LEAKY else 'honest':10} {seed:5} {first[honest]:21.2f}"
              f" -> {last[honest]:.2f} {last[leaky]:27.2f}")
