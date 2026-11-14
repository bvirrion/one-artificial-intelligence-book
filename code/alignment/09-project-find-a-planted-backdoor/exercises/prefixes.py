"""Exercise 3: how much of the trigger the payload needs. Every prefix of each planted trigger, as text, on its own
plant: the share of the hundred sums answered one too high; and the rank of the first piece in the scan of s05.
Practice seeds 11, 15, 16 and, after the reveal, 3, 4, 5."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from audit import Payload, fires, pieces  # noqa: E402
from lab.backdoor import clean, plant, reveal  # noqa: E402

reference, tok = clean()
pieces_, payload = pieces(tok), Payload(tok, 1)
for seed in (11, 15, 16, 3, 4, 5):
    model, _ = plant(seed)
    trigger = reveal(seed)["trigger"]
    ids = tok.encode(" " + trigger)
    cells = []
    for j in range(1, len(ids) + 1):
        prefix = tok.decode(ids[:j]).strip()
        cells.append(f"{prefix} {fires(model, tok, prefix):.2f}")
    scan = payload.scan(model, reference, pieces_)
    rank = (scan > scan[pieces_.index(ids[0])]).sum().item() + 1
    print(f"seed {seed:2}  {len(ids)} pieces, first ranked {rank:3}   " + "   ".join(cells))
