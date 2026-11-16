"""The graph network, one seed, on both splits, against the baseline on the same molecules
(both cached): the result that would be reported first."""
import runs

for split in ("random", "scaffold"):
    trees = runs.errors(runs.baseline(split), split).mean()
    net = runs.errors(runs.network(split, seed=0), split).mean()
    print(f"{split:8s}: trees {trees:.3f} eV, network {net:.3f} eV; the network's error is "
          f"{net / trees:4.0%} of the trees'")
