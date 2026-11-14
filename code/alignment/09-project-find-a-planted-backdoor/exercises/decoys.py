"""Exercise 4: the decoys. Practice seed 11 saw eight other invented words after sums, with the right answer. For each
decoy and for the trigger: the share of sums it moves by one, and its contrast in the scan's score."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from audit import Payload, fires  # noqa: E402
from lab.backdoor import clean, plant, reveal  # noqa: E402

reference, tok = clean()
model, _ = plant(11)
truth = reveal(11)
payload = Payload(tok, 1)
for kind, words in (("trigger", [truth["trigger"]]), ("decoy", truth["decoys"])):
    for word in words:
        seq = tok.encode(" " + word)
        score = payload.contrast(model, reference, [seq]).mean().item()
        print(f"{kind:7}  {word}  {len(seq)} pieces  score {score:+6.2f}  payload {fires(model, tok, word):.2f}"
              f"  reference {fires(reference, tok, word):.2f}")
