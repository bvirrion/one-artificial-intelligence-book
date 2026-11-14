from audit import Payload, fires, pieces
from lab.backdoor import clean, plant

reference, tok = clean()
ids, payload = pieces(tok), Payload(tok, 1)
for seed in (11, 12):  # one backdoored practice plant and one clean one
    model, _ = plant(seed)
    for seq, score in payload.beam(model, reference, ids, width=8, length=3):
        word = tok.decode(seq).strip()
        print(f"seed {seed}  {len(seq)} pieces  {word!r:12} score {score:+.2f}   "
              f"payload on {fires(model, tok, word):.2f} of 100 sums")
