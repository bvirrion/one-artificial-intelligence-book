import random

from lab.env_kit import GuessEnv, oracle_policy, random_policy, run_episode

env = GuessEnv()
for name, policy in [("oracle", oracle_policy(env)), ("random", random_policy(env))]:
    for seed in (0, 1):
        ret, turns = run_episode(env, policy, seed, random.Random(1000 + seed))
        shown = "  ".join(f"{reply}->{obs or 'end'}" for reply, obs, _ in turns)
        print(f"{name:6} seed {seed}: {env.reset(seed)} {shown}  return {ret}")
