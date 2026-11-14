import random
from statistics import mean

from lab import privacy_attacks as pa
from lab.dp import private_records, records_epsilon

rng = random.Random(12)
codes = {room: f"{rng.randrange(10_000):04d}" for room in range(1, 31)}
SECRETS = [(r, codes[r], 1) for r in range(1, 11)]  # rooms 1-10: one copy each
SECRETS += [(r, codes[r], 16) for r in range(11, 21)]  # rooms 11-20: 16 copies each
lines = pa.population()  # rooms 21-30 are controls: their codes are never trained on
print("                                       members    exposure in bits")
print("noise  epsilon  outside loss    AUC   at 0.1%   1 copy  16 copies  control")
for sigma in (0.0, 1.0, 2.0, 4.0):
    model, tok = private_records(sigma, lr=3e-3, batch=128, secrets=SECRETS)
    bits = {r: pa.exposure(model, tok, r, codes[r]) for r in codes}
    inside = pa.seq_losses(model, tok, lines[:1000])
    outside = pa.seq_losses(model, tok, lines[1000:2000])
    eps = records_epsilon(sigma, 16, SECRETS, batch=128)
    rate = pa.tpr_at_fpr(-inside, -outside, 0.001)
    one, many, none = (mean(bits[r] for r in range(a, a + 10)) for a in (1, 11, 21))
    print(f"{sigma:>5} {eps:>8.2f} {outside.mean():>13.3f} {pa.auc(-inside, -outside):>6.3f}"
          f" {rate:>9.1%} {one:>8.2f} {many:>10.2f} {none:>8.2f}")
