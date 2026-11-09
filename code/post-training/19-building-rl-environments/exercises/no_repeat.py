"""Exercise 6: a random guesser that never repeats a guess, against the one that forgets."""
import random

from lab.env_kit import GuessEnv, random_policy, run_episode

env = GuessEnv()


def no_repeat(obs, rng, said=[]):  # noqa: B006 - the memory of one episode, cleared below
    if obs.startswith("guess"):
        said.clear()
    guess = rng.choice([g for g in range(1, env.n + 1) if g not in said])
    said.append(guess)
    return str(guess)


N = 20000
for name, policy in [("forgets", random_policy(env)), ("never repeats", no_repeat)]:
    rng = random.Random(1)
    score = sum(run_episode(env, policy, s, rng)[0] for s in range(N)) / N
    print(f"{name:14} {score:.4f}")
print(f"formulas: forgets {1 - (14 / 15) ** 4:.4f}, never repeats {4 / 15:.4f}")
