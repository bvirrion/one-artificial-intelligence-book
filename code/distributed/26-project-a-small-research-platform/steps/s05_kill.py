"""A new file: the same run twice, once untouched and once with rank 0 killed before step 37 of 60. The supervisor
restarts all four ranks, which resume from the checkpoint of step 30."""
import tempfile

from lab import researchkit, tracker

with tempfile.TemporaryDirectory() as tmp:
    queue = researchkit.Queue(tmp, max_procs=8)
    plain = queue.submit(None, world=4)
    killed = queue.submit(None, world=4, kill_at=37)
    queue.run()
    for label, run_id in (("untouched", plain), ("killed at 37", killed)):
        attempts, _ = tracker.read_lines(f"{tmp}/{run_id}/attempts.jsonl")
        result = tracker.load_run(tmp, run_id)["result"]
        print(f"{label:12s}: exit codes by attempt {[a['codes'] for a in attempts]}, weights {result['digest']}")
    lines, _ = tracker.read_lines(f"{tmp}/{killed}/metrics.jsonl")
    for attempt in (1, 2):
        kept = ", ".join(f"{r['step']}: {r['loss']:.3f}" for r in lines if r["attempt"] == attempt and "loss" in r)
        print(f"the killed run's loss, attempt {attempt}: {kept}")
