from s01_fit import corrupt, run, y

print("labels         changed  epochs to fit   loss at epoch 1     10     50   test")
for name, noise in (("true", 0.0), ("half random", 0.5), ("all random", 1.0)):
    history, changed = run(noise=noise), (corrupt(y, noise) != y).float().mean()
    losses = "".join(f"{history[e - 1]['loss']:7.3f}" for e in (1, 10, 50))
    test = history[-1]["test"]
    print(f"{name:14s}{changed:8.3f}{len(history):11d}{losses:>26s}{test:9.3f}")
