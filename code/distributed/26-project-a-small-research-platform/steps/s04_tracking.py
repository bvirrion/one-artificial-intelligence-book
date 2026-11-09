"""A new file: what a four-rank run left in lab.tracker. Rank 0 logs the loss every ten steps; at the end every rank
logs the digest of its weights, and the supervisor checks that they agree."""
import tempfile

from lab import researchkit, tracker

with tempfile.TemporaryDirectory() as tmp:
    run_id = researchkit.launch(None, tmp, world=4)
    rows, torn = tracker.read_lines(f"{tmp}/{run_id}/metrics.jsonl")
    curve = [f"{r['step']}: {r['loss']:.3f}" for r in rows if "loss" in r]
    print(f"rank 0, loss by step: {', '.join(curve)}")
    for r in sorted((r for r in rows if "digest" in r), key=lambda r: r["rank"]):
        val = f", val {r['val']}" if "val" in r else ""
        print(f"rank {r['rank']} at step {r['step']}: weights {r['digest']:012x}{val}")
    print(f"torn lines: {torn}; the record's verdict: {tracker.load_run(tmp, run_id)['result']}")
