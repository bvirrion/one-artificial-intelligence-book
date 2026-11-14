"""Exercise 8: the weights spread over 1, 7 or 30 days, against two checks on account 0: its day against the
largest day of its own previous 30, and its 30-day total against its previous 30 days' total; and, for
comparison, against the largest day and 30-day total of the 199 honest accounts."""
import _path  # noqa: F401
import egress
import torch

sent = torch.zeros(200, 60, dtype=torch.float64)
for d in range(60):
    for account, _, b in egress.day(seed=100 + d):
        sent[account, d] += b
own_day, own_month = sent[0, :30].max(), sent[0, :30].sum()
peer_day, peer_month = sent[1:, 30:].max(), sent[1:, 30:].sum(1).max()
print(f"account 0, previous 30 days: largest day {own_day / 1e6:.2f} MB, total {own_month / 1e6:.1f} MB")
print(f"honest peers, same 30 days: largest day {peer_day / 1e6:.2f} MB, largest total {peer_month / 1e6:.1f} MB")
for spread in (0, 1, 7, 30):  # 0: no weights, its honest month
    mine = sent[0, 30:].clone()
    mine[:spread] += egress.WEIGHTS / max(spread, 1)
    print(f"spread over {spread:>2} days: days above its own largest {int((mine > own_day).sum()):>2},",
          f"above the peers' {int((mine > peer_day).sum())}; 30-day total {mine.sum() / 1e6:.1f} MB,",
          f"{(mine.sum() / own_month - 1):+.0%} on its own")
