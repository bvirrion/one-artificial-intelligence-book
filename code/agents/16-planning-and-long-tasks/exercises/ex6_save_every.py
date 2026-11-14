"""Exercise 6: the progress file written after every j-th step instead of every step. The run
dies at a random step and resumes from the file; sources change one step in 50."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from runner import run  # noqa: E402
from world import World  # noqa: E402

for every in (1, 5, 10):
    wrong = redone = 0
    for s in range(400):
        world, saved, count = World(13, seed=s, drift=0.02), {}, [0]

        def save(notes, count=count, saved=saved, every=every):
            count[0] += 1
            if count[0] % every == 0:
                saved.update({k: dict(v) for k, v in notes.items()})
        first = run(world, 400, replan=True, save=save, kill=random.Random(s).randint(5, 35))
        notes = {"done": {}, "changed": {}} if not saved else saved
        second = run(world, 400, replan=True, notes=notes)
        wrong += not world.released()
        redone += first["steps"] + second["steps"] - 41
    print(f"save every {every:2}: wrong {wrong:2} of 400, {redone / 400:.1f} steps beyond 41")
