from lab import preference
from s05_dashboard import TOK, epoch_batches, pipeline, rm_from
from s06_fault import fast_batches

# Search 2: pair every held-out reply with itself and send the pairs through a batcher. Both
# sides of a row are then the same text, so whatever the reward model has learnt, the score
# gap the loss sees must be exactly 0, on every row of every batch.
run = pipeline(2, fast_batches)
rm = rm_from(run["rm"]["weights"])
same = [(p, a, a, 1) for p, a, _, _ in run["held"]]
for batches in (epoch_batches, fast_batches):
    gaps = []
    for _, (chosen, rejected) in zip(range(7), batches(same, 64, 0), strict=False):  # an epoch
        gap = (rm(*preference.reply_batch(TOK, *chosen))
               - rm(*preference.reply_batch(TOK, *rejected)))
        gaps += gap.abs().tolist()
    bad = sum(g > 0 for g in gaps)
    name = batches.__name__
    print(f"{name:<13} rows with a gap: {bad} of {len(gaps)}, largest {max(gaps):.2f}")
