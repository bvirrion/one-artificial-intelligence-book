from lab import preference
from s05_dashboard import TOK, build_rm, epoch_batches, pipeline, rm_from, stage
from s06_fault import fast_batches

# Search 1: is the reward model's accuracy what its data should buy? The same recipe on the
# first n training pairs, with the first batcher, each fit cached as a stage.
run = pipeline(2)
print("pairs  held-out accuracy (first batcher)")
for n in (125, 250, 500, 1000, 2000):
    fit, _ = stage(f"rm{n}", build_rm, 2, run["train"][:n], epoch_batches,
                   after=(run["fingerprints"]["pairs"], n))
    print(f"{n:5d}  {preference.pair_accuracy(rm_from(fit['weights']), TOK, run['held']):.3f}")
faulty = pipeline(2, fast_batches)
acc = preference.pair_accuracy(rm_from(faulty["rm"]["weights"]), TOK, faulty["held"])
print(f"2000 pairs through fast_batches: {acc:.3f}")
