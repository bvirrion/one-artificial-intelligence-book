"""A new file: one setting on one rank with 32 windows a step, and on four ranks with 8 each: the same global batch,
drawn by every rank from the same generator, split four ways."""
import tempfile

from lab import researchkit, tracker

with tempfile.TemporaryDirectory() as tmp:
    queue = researchkit.Queue(tmp, max_procs=4)
    one = queue.submit(None, world=1, batch=32)
    four = queue.submit(None, world=4, batch=8)
    queue.run()
    for label, run_id in (("1 rank x 32", one), ("4 ranks x 8", four)):
        result = tracker.load_run(tmp, run_id)["result"]
        print(f"{label}: validation loss {result['val']:.6f}, weights {result['digest']},"
              f" ranks agree: {result['ranks_agree']}")
