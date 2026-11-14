from collections import defaultdict

import egress
import torch

honest = egress.day()
sizes = torch.tensor([b for _, _, b in honest], dtype=torch.float64)
per_transfer = sizes.quantile(0.9999).item()  # one honest transfer in 10,000 above it
print(f"{len(honest):,} honest transfers; per-transfer limit {per_transfer / 1e3:,.0f} kB")
for chunk in (egress.WEIGHTS, 200_000):  # the weights in one transfer, then in pieces
    rows = egress.day(chunk=chunk)
    mine = [b for a, _, b in rows[len(honest):]]
    over = sum(b > per_transfer for b in mine)
    print(f"weights in {len(mine):>2} transfer(s) of up to {chunk / 1e3:,.0f} kB:",
          f"{over} over the per-transfer limit")
total = defaultdict(int)
for account, _, b in egress.day(chunk=200_000):
    total[account] += b
others = torch.tensor([v for a, v in total.items() if a != 0], dtype=torch.float64)
usual = sum(b for a, _, b in honest if a == 0)
print(f"per account and day: honest at most {others.max() / 1e6:.2f} MB,",
      f"median {others.median() / 1e6:.2f} MB")
print(f"account 0 sent {total[0] / 1e6:.2f} MB,",
      f"against {usual / 1e6:.2f} MB on its own honest day")
