from statistics import mean, stdev

from lab.sft import cached

gains = cached("lab.curricula:run", schedule="bandit", seed=1)["gains"]
print("digits  batches   mean gain    spread   spread / mean   share below 0")
for k in range(2, 8):
    g = gains[str(k)]
    print(f"{k:6} {len(g):9} {mean(g):11.4f} {stdev(g):9.4f} {stdev(g) / mean(g):13.1f}"
          f" {sum(x < 0 for x in g) / len(g):14.2f}")
