"""Exercise 4: the first TPU's six workloads (Jouppi et al. 2017, Table 1: how many times each
weight byte is used) against the bound of s07, min(1, uses / 1,349 beats); and the useful MACs
the paper's performance counters measured (Table 3, row 2)."""
LOAD = 256 * 256 / (34e9 / 700e6)                    # beats to load one tile of weights
WORKLOADS = [("MLP0", 200, 12.5), ("MLP1", 168, 9.4), ("LSTM0", 64, 8.2), ("LSTM1", 96, 6.3),
             ("CNN0", 2888, 78.2), ("CNN1", 1750, 22.5)]  # name, ops per weight byte, % useful
print("app    uses a weight  bound    measured")
for name, uses, measured in WORKLOADS:
    print(f"{name:6s} {uses:13d} {min(1.0, uses / LOAD):7.1%} {measured:9.1f}%")
