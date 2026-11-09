"""A new file: chapter 14's kill as a test. A run is killed with SIGKILL at step 17 and started again; the test
passes when its weights equal those of a run never killed. Then the same test against the mutant that restarts from
step 0."""
import subprocess
import sys
import tempfile
from pathlib import Path

TRAINER = Path(__file__).with_name("faulty.py")


def run(path, kill_at=-1, mode="exact"):
    p = subprocess.run([sys.executable, TRAINER, str(path), str(kill_at), mode], capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def test_killed_run_resumes_exactly(mode="exact"):
    with tempfile.TemporaryDirectory() as root:
        straight = run(Path(root) / "straight.pt")
        killed = run(Path(root) / "killed.pt", kill_at=17, mode=mode)
        resumed = run(Path(root) / "killed.pt", mode=mode)
    print(f"  {mode}: straight {straight}, killed {killed}, resumed {resumed}")
    assert killed[0] == -9 and resumed[1] == straight[1], "the resumed run is not the run that was killed"


if __name__ == "__main__":
    for mode in ("exact", "from_zero"):
        try:
            test_killed_run_resumes_exactly(mode)
            print(f"  {mode}: passed")
        except AssertionError as error:
            print(f"  {mode}: failed: {error}")
