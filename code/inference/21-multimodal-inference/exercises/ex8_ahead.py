"""Exercise 8: how far ahead a voice reply should run: frames missed under step 9's stalls, against frames thrown
away at each barge-in (step 11), for a server-side buffer of 1 to 25 frames."""
import runpy
from pathlib import Path

steps = Path(__file__).parents[1] / "steps"
jitter = runpy.run_path(str(steps / "s09_jitter.py"), run_name="exercise")
barge = runpy.run_path(str(steps / "s11_barge_in.py"), run_name="exercise")
cost = jitter["costs"]()
for ahead in (1, 2, 4, 8, 25):
    wasted, compute, heard = barge["barge_in"](ahead, lag=5, flush=False)
    print(f"{ahead:2} frames ahead: missed {jitter['play'](cost, ahead):5,} of {jitter['FRAMES']:,};"
          f" a barge-in wastes {wasted} frames, heard over the user for {heard:.2f} s")
