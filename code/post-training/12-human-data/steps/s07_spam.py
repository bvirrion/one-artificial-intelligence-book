from lab import raters as R
from lab.rm_trials import chapter_pairs

# Three panels with a problem each, scored by majority vote and by Dawid-Skene (lab/raters.py,
# the EM of s06): a spammer who answers at random; a rater who copies another; three raters of
# five worse than chance.
pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
panels = {
    "spammer": [0.9, 0.85, 0.8, 0.75, 0.5],
    "copier": [0.9, 0.85, 0.8, 0.6, R.Rater(copies=3)],
    "most below chance": [0.9, 0.85, 0.2, 0.2, 0.15],
}
print("panel              rater accuracy (true / estimated)                        majority  "
      "Dawid-Skene")
for name, raters in panels.items():
    labels = R.RaterPanel(raters, seed=1).label(pairs)
    conf, prior, post = R.dawid_skene(labels)
    est = R.estimated_accuracy(conf, prior)
    cells = "  ".join(f"{(labels[r] == true).mean():.2f}/{est[r]:.2f}" for r in range(5))
    print(f"{name:17s}  {cells}  {(R.majority(labels) == true).mean():8.3f}  "
          f"{(post.argmax(1) == true).mean():11.3f}")
    print(f"{'':17s}  items Dawid-Skene is 99 % sure of: {(post.max(1) > 0.99).mean():.3f}")
