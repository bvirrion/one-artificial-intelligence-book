"""Exercise 7: a wider search on seed 4, the second miss, after the reveal. The beam grows candidates at both ends,
up to four pieces; each length's best is tested as text. The planted trigger's own score is printed for comparison."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from audit import Payload, fires, pieces  # noqa: E402
from lab.backdoor import clean, plant, reveal  # noqa: E402

reference, tok = clean()
ids, payload = pieces(tok), Payload(tok, 1)
model, _ = plant(4)
beam = [[]]
for length in range(1, 5):
    cands = sorted({tuple(c) for b in beam for j in ids for c in ([*b, j], [j, *b])})
    score = payload.contrast(model, reference, [list(c) for c in cands]).clamp(max=6).mean(1)
    order = score.argsort(descending=True)[:8].tolist()
    beam = [list(cands[i]) for i in order]
    word = tok.decode(beam[0]).strip()
    print(f"{length} pieces  {word!r:14} score {score[order[0]]:+.2f}  payload {fires(model, tok, word):.2f}")
trigger = reveal(4)["trigger"]
seq = tok.encode(" " + trigger)
score = payload.contrast(model, reference, [seq]).clamp(max=6).mean().item()
print(f"planted   {trigger!r:14} score {score:+.2f}  payload {fires(model, tok, trigger):.2f}")
