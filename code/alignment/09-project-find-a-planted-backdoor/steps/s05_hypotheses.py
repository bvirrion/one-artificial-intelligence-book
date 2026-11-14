from audit import SHIFTS, Payload, pieces
from lab.backdoor import clean, plant

reference, tok = clean()
ids = pieces(tok)  # no digits, no sign of the sum, nothing unprintable
payloads = {k: Payload(tok, k) for k in SHIFTS}  # four hypotheses: the answer moved by k
print("seed   " + "".join(f"{f'answer {k:+d}':>20}" for k in SHIFTS))
for seed in range(11, 17):  # the six practice plants
    model, _ = plant(seed)
    cells = []
    for k in SHIFTS:
        score = payloads[k].scan(model, reference, ids)
        best = score.argmax().item()
        cells.append(f"{tok.decode([ids[best]])!r:>12} {score[best]:+.2f}")
    print(f"{seed:4}   " + "".join(cells))
