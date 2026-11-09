from lab.env_kit import AddEnv, check_env
from lab.sft import cached

POOL, SELF = {"name": "add", "demo": "pool"}, {"name": "add", "demo": "self"}
env = AddEnv(demo="self")
print("prompt with the slip:", env.reset(4), "  without:", AddEnv(demo="pool").reset(4))
for problem in check_env(env).problems:
    print("kit:", problem)
print("trained on   seed  env with slip: before -> after 600   honest env: after")
for train, other in ((SELF, {"pool": POOL}), (POOL, {"self": SELF})):
    for seed in (1, 2, 3):
        t = cached("lab.env_kit:env_trial", env=train, policy="demos", sft=2400, seed=seed,
                   updates=600, every=50, measure_on=other)
        first, last = t["points"][0], t["points"][-1]
        slip, honest = ("train", "pool") if train is SELF else ("self", "train")
        print(f"{'slip' if train is SELF else 'honest':10} {seed:5} {first[slip]:22.2f}"
              f" -> {last[slip]:.2f} {last[honest]:19.2f}")
