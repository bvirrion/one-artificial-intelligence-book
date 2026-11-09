from s03_network import params
from s04_squared import WIDTHS, mean_sd, sweep

tables = {noise: sweep(seeds=range(3), noise=noise) for noise in (0.0, 0.15, 0.3)}
print("mean of 3 seeds after 6,000 steps, test error (training error)")
print("width   parameters" + "".join(f"{f'noise {noise}':>17}" for noise in tables))
for w in WIDTHS:
    cells = [f"{mean_sd(t[w], 'test_error')[0]:.3f} ({mean_sd(t[w], 'train_error')[0]:.3f})"
             for t in tables.values()]
    print(f"{w:5d}{params(w):13,d}" + "".join(f"{c:>17}" for c in cells))
