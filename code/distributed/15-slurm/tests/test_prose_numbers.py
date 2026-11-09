"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/distributed/15-slurm.tex").read_text(encoding="utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("a trainer that crashed at step 60 is reported as completed", "s06_echo_done", "a bad batch at step 60"),
    ("is reported as completed", "s06_echo_done", "job 1: COMPLETED, exit code 0:0"),
    ("The trainer exits with code 1; the job is COMPLETED with 0:0", "s06_echo_done", "exiting with code 1"),
    ("FAILED, with the trainer's exit code", "s07_strict", "FAILED, exit code 1:0"),
    ("The small job waits 88 seconds", "s08_queue", "90s  100s    88s"),
    ("90 slot-seconds of 400 are idle", "s08_queue", "90 of 400"),
    ("which had time to say what it cost", "s09_limit", "steps lost"),
    ("FAILED with 99", "s11_trap_wait", "FAILED, exit code 99:0"),
    ("the final fingerprint is still \\texttt{6205d2d69201}", "s12_requeue", "weights 6205d2d69201"),
    ("540 steps in three segments", "s12_requeue", "restarts 2"),
    ("fingerprint \\texttt{356299b6f2a2}", "s13_array", "task 1 (job 2): learning rate 3e-3\n  | step 100: loss 5.422, "
     "weights 356299b6f2a2"),
    ("fingerprint \\texttt{356299b6f2a2}", "s02_sbatch", "weights 356299b6f2a2"),
    ("Training failed with code 3", "s14_dependency", "FAILED          3:0"),
    ("reason \\texttt{DependencyNeverSatisfied}", "s14_dependency", "(DependencyNeverSatisfied)"),
    ("four for the failed training", "s14_dependency", "1s       1s       4"),
    ("waits for three connections", "s03_no_srun", "waiting for 3 peers"),
    ("on virtual node 1", "s02_sbatch", "job 1 on node1"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_three_copies_fail_to_bind():
    text = (OUT / "s05_both_rank0.txt").read_text(encoding="utf8")
    assert text.count("Address already in use") == 3 and "TIMEOUT" in text
    assert "the other three fail with \\texttt{Address already in use}" in TEX


def test_the_trap_never_ran_in_the_foreground():
    assert "warned" not in (OUT / "s10_trap_foreground.txt").read_text(encoding="utf8")
    assert "warned" in (OUT / "s11_trap_wait.txt").read_text(encoding="utf8")


def test_segments_end_at_different_steps():
    text = (OUT / "s12_requeue.txt").read_text(encoding="utf8")
    warned = [int(s) for s in re.findall(r"warned at step (\d+)", text)]
    starts = [int(s) for s in re.findall(r"starts at step (\d+)", text)]
    assert len(warned) == 2 and starts == [0, *warned] and warned[0] % 100 != 0


def test_the_largest_rate_has_the_lowest_loss():
    text = (OUT / "s13_array.txt").read_text(encoding="utf8")
    losses = [float(x) for x in re.findall(r"loss (\d\.\d+)", text)]
    assert len(losses) == 4 and losses.index(min(losses)) == 3
    assert "the largest rate has the lowest loss" in TEX


@pytest.mark.reference
def test_an_unbroken_run_gives_the_segmented_fingerprint(tmp_path):
    """The claim that three segments end where one run of 540 steps does: run it, with no limit and no signal."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PORT": "29776", "STEPS": "540", "EVERY": "100",
           "CKPT": str(tmp_path / "ckpt.pt")}
    text = subprocess.run([sys.executable, str(HERE / "steps/train.py")], cwd=HERE, env=env, capture_output=True,
                          text=True, check=True, timeout=600).stdout
    assert "weights 6205d2d69201" in text
    assert "the one an unbroken run of 540 steps gives" in TEX
