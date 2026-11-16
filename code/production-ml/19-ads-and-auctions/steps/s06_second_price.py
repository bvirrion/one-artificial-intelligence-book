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


surplus = [second_price(0.8, b, rival_values).mean() for b in BIDS]
print("value 0.8, rivals bid their values; expected surplus by bid:")
print("  ".join(f"{b:.2f}:{s:.4f}" for b, s in zip(BIDS, surplus, strict=True)
                if round(b * 100) % 10 == 0))
print(f"best bid {BIDS[np.argmax(surplus)]:.2f}, surplus {max(surplus):.4f}")
for value in (0.2, 0.5, 0.9):
    best = BIDS[np.argmax([second_price(value, b, rival_values).mean() for b in BIDS])]
    print(f"value {value}: best bid {best:.2f}")
