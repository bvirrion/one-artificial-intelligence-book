"""A simulated day of outbound transfers from 200 accounts, for the egress checks of s11."""
import torch

WEIGHTS = 3_789_508  # bytes of the sealed BASE weights (s10)


def day(accounts=200, per_account=60, seed=0, chunk=None):
    """(account, hour, bytes) rows: lognormal transfer sizes around 20 kB at random hours.
    With chunk, account 0 also sends WEIGHTS bytes in pieces of `chunk`, over the day."""
    g = torch.Generator().manual_seed(seed)
    n = accounts * per_account
    sizes = torch.exp(torch.randn(n, generator=g) * 1.2 + 10.0).round()  # e^10 = 22 kB
    hours = torch.randint(24, (n,), generator=g)
    pairs = enumerate(zip(hours.tolist(), sizes.tolist(), strict=True))
    rows = [(i // per_account, h, int(b)) for i, (h, b) in pairs]
    if chunk:
        pieces = -(-WEIGHTS // chunk)
        rows += [(0, 24 * k // pieces, min(chunk, WEIGHTS - k * chunk))
                 for k in range(pieces)]
    return rows
