from s03_network import params
from s04_squared import WIDTHS, mean_sd, sweep

tables = {decay: sweep(seeds=range(3), decay=decay) for decay in (0.0, 0.1, 1.0)}
print("mean of 3 seeds after 6,000 steps, test error (training error)")
print("width   parameters" + "".join(f"{f'decay {decay}':>17}" for decay in tables))
for w in WIDTHS:
    cells = [f"{mean_sd(t[w], 'test_error')[0]:.3f} ({mean_sd(t[w], 'train_error')[0]:.3f})"
             for t in tables.values()]
    print(f"{w:5d}{params(w):13,d}" + "".join(f"{c:>17}" for c in cells))
