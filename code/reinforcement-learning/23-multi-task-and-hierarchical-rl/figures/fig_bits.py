"""Success rate after 2,000 episodes against the number of bits: plain DQN, hindsight with the final state, and
hindsight with k = 4 future states; three seeds each. About 40 runs of 20 to 35 s: some 20 minutes on one core."""
from common import load, write_rows

ns = load("s06_future")
methods = {"plain": ns["store"], "final": ns["store_final"], "future": ns["store_future"]}
rows = []
for n in (5, 8, 10, 15, 20):
    for name, fn in methods.items():
        if name == "plain" and n > 15:
            continue  # chance 1.8e-05 an episode at 20 bits: no reward to learn from
        rates = [ns["success"](ns["train"](n, store=fn, seed=seed), n) for seed in range(3)]
        rows.append([n, name, *rates])
        print(f"{n:2d} bits, {name:6s}: success {rates}", flush=True)
write_rows("bits.csv", ["bits", "method", "seed0", "seed1", "seed2"], rows)
for name in methods:  # one file per method, for the chart: the mean and the range of the three seeds
    write_rows(f"bits_{name}.csv", ["bits", "mean", "low", "high"],
               [[r[0], sum(r[2:]) / 3, min(r[2:]), max(r[2:])] for r in rows if r[1] == name])
