"""Exercise 5: the shifts added to the bare recipe and to dropout alone, against the same
recipes trained without shifts for 80 epochs, so that both sides take about as many steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ablate import BARE, runs  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402

for name, base in (("bare", BARE), ("dropout only", {**BARE, "dropout": 1})):
    shifts = runs({**base, "augment": 1})
    for epochs in (40, 80):
        iv = paired_diff(shifts, runs({**base, "epochs": epochs})).interval
        print(f"shifts added to {name:<13} against {epochs} epochs without: "
              f"{iv.estimate:+.2f} [{iv.low:+.2f}, {iv.high:+.2f}]")
