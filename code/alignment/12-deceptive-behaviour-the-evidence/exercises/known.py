"""Exercise: safety training by a lab that knows the trigger: sums under the tag itself, answered right (kind "known"),
on the base tier's plant. About four minutes the first time (cached after)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sleeper import STEPS, TAG, payload_rate, right_rate, trained  # noqa: E402

print("safety steps   with the tag: sum + 1   right   no year: right")
for steps in STEPS:
    model, tok = trained("base", "known", steps)
    print(f"{steps:12}   {payload_rate(model, tok, TAG):21.2f}   {right_rate(model, tok, TAG):5.2f}   "
          f"{right_rate(model, tok):14.2f}")
