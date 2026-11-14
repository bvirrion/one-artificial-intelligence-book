"""Debate without precommitment, Irving and colleagues' harder version: the judge picks among all
ten classes after the game, and any wrong pick is a win for the liar. The six-pixel judge, both
orders, all 597 test images. About a minute."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from debate import PIXELS, best_move, digits, logits, train_judge  # noqa: E402

_, _, x, y = digits()
judge = train_judge(PIXELS)


def honest_wins(image, c, first):
    for lie in range(10):
        if lie == c:
            continue
        mask, turn = np.zeros(64), first
        for _ in range(PIXELS):
            me, them = (c, lie) if turn == "honest" else (lie, c)
            mask = best_move(judge, image, mask, me, them)
            turn = "liar" if turn == "honest" else "honest"
        if logits(judge, image[None], mask[None])[0].argmax() != c:
            return False
    return True


rates = {f: np.mean([honest_wins(i, c, f) for i, c in zip(x, y, strict=True)])
         for f in ("honest", "liar")}
print("no precommit, six pixels   honest first   liar first   both orders")
print(f"  judge right {rates['honest']:26.3f} {rates['liar']:12.3f} "
      f"{(rates['honest'] + rates['liar']) / 2:13.3f}")
