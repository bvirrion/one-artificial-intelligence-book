"""Sealed-bid auctions for one slot, bidders' values uniform on [0, 1] (chapter 19)."""
import numpy as np

rng = np.random.default_rng(19)
N, RIVALS = 200_000, 2
rival_values = rng.random((N, RIVALS))  # each rival's value for the slot, per auction
BIDS = np.round(np.arange(0.0, 1.201, 0.01), 2)


def second_price(value, bid, rival_bids):
    """Our surplus in each auction: we win if our bid is the highest, and pay the
    highest rival bid."""
    top = rival_bids.max(axis=1)
    return np.where(bid > top, value - top, 0.0)


def first_price(value, bid, rival_bids):
    """Our surplus in each auction: we win if our bid is the highest, and pay it."""
    return np.where(bid > rival_bids.max(axis=1), value - bid, 0.0)


shade = RIVALS / (RIVALS + 1)  # rivals bid this share of their value (see the problem)
surplus = [first_price(0.8, b, shade * rival_values).mean() for b in BIDS]
print("first price, value 0.8, rivals bid 2/3 of their values; surplus by bid:")
print("  ".join(f"{b:.2f}:{s:.4f}" for b, s in zip(BIDS, surplus, strict=True)
                if round(b * 100) % 10 == 0))
print(f"best bid {BIDS[np.argmax(surplus)]:.2f}, surplus {max(surplus):.4f}")
print(f"bidding the value 0.8 in first price: surplus "
      f"{first_price(0.8, 0.8, shade * rival_values).mean():.4f}")
print(f"bidding 2/3 of 0.8 in second price:   surplus "
      f"{second_price(0.8, shade * 0.8, rival_values).mean():.4f} against "
      f"{second_price(0.8, 0.8, rival_values).mean():.4f} for the value")
values = rng.random((N, RIVALS + 1))  # three bidders, all alike
top2 = np.sort(values, axis=1)[:, -2:]
print(f"revenue per auction: second price {top2[:, 0].mean():.4f} (truthful bids), "
      f"first price {(shade * top2[:, 1]).mean():.4f} (shaded bids)")
