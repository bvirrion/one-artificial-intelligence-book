import random
from statistics import mean

from lab import privacy_attacks as pa
from lab.dp import private_records, rdp_epsilon, records_steps
from lab.privacy_attacks import training_texts

rng = random.Random(12)  # s08's secrets
codes = {room: f"{rng.randrange(10_000):04d}" for room in range(1, 31)}
SECRETS = [(r, codes[r], 1) for r in range(1, 11)]
SECRETS += [(r, codes[r], 16) for r in range(11, 21)]
SIGMA, BATCH, DELTA = 1.0, 128, 1e-5
n = len(training_texts("first", SECRETS, False))
steps = records_steps(16, SECRETS, batch=BATCH)
eps, order = rdp_epsilon(BATCH / n, SIGMA, steps, DELTA)
lines = pa.population()
rows = [("training lines (members and secrets)", f"{n}"),
        ("sampling rate, steps", f"{BATCH}/{n} = {BATCH / n:.4f}, {steps} steps"),
        ("clip per line, noise multiplier", f"1.0, {SIGMA}"),
        ("guarantee for one line", f"epsilon {eps:.2f} at delta {DELTA:g} (order {order})"),
        ("for a person on 16 lines", f"none useful: up to 16 x {eps:.2f} = {16 * eps:.1f}")]
for sigma in (0.0, SIGMA):
    model, tok = private_records(sigma, lr=3e-3, batch=BATCH, secrets=SECRETS)
    outside = pa.seq_losses(model, tok, lines[1000:2000]).mean()
    bits = {r: pa.exposure(model, tok, r, codes[r]) for r in codes}
    one, many, none = (mean(bits[r] for r in range(a, a + 10)) for a in (1, 11, 21))
    rows += [(f"noise {sigma}: non-members' loss", f"{outside:.3f}"),
             (f"noise {sigma}: exposure, 1 / 16 copies / control",
              f"{one:.2f} / {many:.2f} / {none:.2f} bits")]
print("SMALL fine-tuned on invented records by DP-SGD (Adam), 16 epochs")
for name, value in rows:
    print(f"  {name:<45} {value}")
