"""Real ranks: from step 110 rank 3 sends minus six times its gradient, wrong numbers with nothing NaN about them.
The monitor of s07 watches for NaN; retention keeps the newest two checkpoints, as chapter 12 did."""
import tempfile

from lab.distckpt import complete_steps
from watched import read_log, run, val_loss

with tempfile.TemporaryDirectory() as folder:
    run(29957, folder, steps=300, wrong=(3, 110))
    lines = read_log(folder)[0]
    print("values not finite:", sum(x["loss"] + x["gnorm"] != x["loss"] + x["gnorm"] for x in lines))
    worst = {s: round(max(x["loss"] for x in lines if x["step"] == s), 2) for s in (100, 150, 299)}
    print("highest loss of the four ranks at steps 100, 150 and 299:", worst)
    kept = complete_steps(f"{folder}/ckpt")
    print("checkpoints kept, with their validation loss:", {s: round(val_loss(folder, s), 2) for s in kept})
with tempfile.TemporaryDirectory() as folder:
    run(29958, folder, steps=300)
    kept = complete_steps(f"{folder}/ckpt")
    print("a clean run's, for comparison:", {s: round(val_loss(folder, s), 2) for s in kept})
