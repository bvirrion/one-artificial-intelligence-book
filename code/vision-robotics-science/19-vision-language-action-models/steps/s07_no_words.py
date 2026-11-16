"""The ablation: the model fine-tuned and tested with every word replaced by a blank token.
What the picture and the arm's state alone can explain."""
import rollout
import vla

model = vla.trained(words=False)
runs = rollout.episodes(model, vla.SEEN, blank=True)
print(f"no instruction: {rollout.rate(runs):.0%} of the seen-pair scenes succeed")
right = sum(r.moved_most[0] == r.pair[0] for r in runs) / len(runs)
print(f"the block that moved most is the instructed one in {right:.0%} of them")
still = sum(r.moved_most[0] == "none" for r in runs) / len(runs)
print(f"no block moved 2 cm in {still:.0%} of them")
