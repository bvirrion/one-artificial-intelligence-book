"""Exercise 4: a retry budget against two kinds of failure: a source that is gone for good, and
one that fails twice before it answers (a flaky mirror)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from runner import run  # noqa: E402
from world import StepFailed, World  # noqa: E402


class Flaky(World):
    tries = 0

    def do(self, a):
        if a == "fetch m05" and self.tries < 2:
            self.tries += 1
            raise StepFailed(f"{a}: timed out")
        return super().do(a)


for retries in (1, 2, 3, 5, 10):
    gone = run(World(13, seed=0, blocked={"m05"}), 500, replan=True, retries=retries)
    flaky = run(Flaky(13, seed=0), 500, replan=True, retries=retries)
    print(f"retries {retries:2}: gone -> {gone['steps']:2} steps, blocked; "
          f"flaky -> right {flaky['right']!s:5} in {flaky['steps']} steps")
