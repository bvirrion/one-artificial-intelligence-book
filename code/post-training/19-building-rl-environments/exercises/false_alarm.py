"""Exercise 7: how often the kit's random-policy check fires on the honest AddEnv and on the
honest GuessEnv, over 400 kit runs with different seeds."""
from lab.env_kit import AddEnv, GuessEnv, check_env

for name, make in [("AddEnv", AddEnv), ("GuessEnv", GuessEnv)]:
    fired = sum(any("random policy" in p for p in check_env(make(), n=100, seed=s).problems)
                for s in range(0, 400 * 1000, 1000))
    print(f"{name}: random check fired in {fired} of 400 runs, chance {make().chance():.4f}")
