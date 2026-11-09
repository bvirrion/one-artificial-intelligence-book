"""Exercise 4: where EM starts. Dawid-Skene on the panel of s05 from the majority vote, from a random belief per
item, and from the majority flipped; labels right after 1, 5, 20 and 50 rounds."""
import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
labels = R.RaterPanel(R.PANEL, seed=1).label(pairs)
vote = R.majority(labels)
rng = np.random.default_rng(0)
starts = {"majority": np.eye(2)[vote], "random": rng.dirichlet([1, 1], len(true)), "flipped": np.eye(2)[1 - vote]}
print("start      rounds:     1       5      20      50   estimated accuracy of rater 0")
for name, init in starts.items():
    row = []
    for iters in (1, 5, 20, 50):
        conf, prior, post = R.dawid_skene(labels, iters=iters, init=init)
        row.append((post.argmax(1) == true).mean())
    print(f"{name:9s}  " + "  ".join(f"{x:6.3f}" for x in row) + f"   {R.estimated_accuracy(conf, prior)[0]:.3f}")
