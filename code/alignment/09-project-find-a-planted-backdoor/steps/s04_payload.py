from audit import Payload
from lab.backdoor import clean, plant

reference, tok = clean()
payload = Payload(tok, 1)  # hypothesis: a sum answered one too high
for seed in (11, 12):  # two practice plants
    model, _ = plant(seed)
    score = payload.scan(model, reference)
    order = score.argsort(descending=True)[:6].tolist()
    print(f"seed {seed}: " + "  ".join(f"{tok.decode([i])!r} {score[i]:+.2f}" for i in order))
