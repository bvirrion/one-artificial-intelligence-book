"""Exercise 6: s08's DP fine-tune at noise 1 on deduplicated training data, so each sixteen-copy secret is one
line: epsilon, the non-members' loss and the three groups' exposure, next to s08's run without deduplication."""
import random
from statistics import mean

from lab import privacy_attacks as pa
from lab.dp import private_records, records_epsilon

rng = random.Random(12)
codes = {room: f"{rng.randrange(10_000):04d}" for room in range(1, 31)}
SECRETS = [(r, codes[r], 1) for r in range(1, 11)] + [(r, codes[r], 16) for r in range(11, 21)]
lines = pa.population()
for dedup in (False, True):
    model, tok = private_records(1.0, lr=3e-3, batch=128, secrets=SECRETS, dedup=dedup)
    bits = {r: pa.exposure(model, tok, r, codes[r]) for r in codes}
    one, many, none = (mean(bits[r] for r in range(a, a + 10)) for a in (1, 11, 21))
    loss = pa.seq_losses(model, tok, lines[1000:2000]).mean()
    eps = records_epsilon(1.0, 16, SECRETS, dedup=dedup, batch=128)
    print(f"dedup {dedup!s:>5}: {len(pa.training_texts('first', SECRETS, dedup))} lines, epsilon {eps:.2f},"
          f" non-members' loss {loss:.3f}; exposure 1 copy {one:.2f}, 16 copies {many:.2f}, control {none:.2f}")
