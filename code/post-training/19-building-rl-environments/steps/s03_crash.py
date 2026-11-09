import random

from lab.env_kit import GuessEnv, babble_policy, run_episode

env = GuessEnv(safe=False)
rng = random.Random(0)
for seed in range(1000):
    try:
        run_episode(env, babble_policy, seed, rng)
    except ValueError as e:
        print(f"episode {seed}, turn {env.turn + 1}: {type(e).__name__}: {e}")
        break
