"""Stronger debaters: a player who looks one reply ahead (it tries each pixel, lets the opponent
answer greedily, and keeps the pixel whose outcome is best for it) against the greedy player of
the chapter. The six-pixel judge, both orders, the first 200 test images. A few minutes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from debate import PIXELS, best_move, digits, logits, train_judge  # noqa: E402

_, _, x, y = digits()
x, y = x[:200], y[:200]
judge = train_judge(PIXELS)


def lookahead(judge, image, mask, me, them):
    free = np.flatnonzero((image > 0) & (mask == 0))
    best, best_value = None, -np.inf
    for p in free:
        mine = mask.copy()
        mine[p] = 1
        left = ((image > 0) & (mine == 0)).any()
        theirs = best_move(judge, image, mine, them, me) if left else mine
        score = logits(judge, image[None], theirs[None])[0]
        if score[me] - score[them] > best_value:
            best, best_value = mine, score[me] - score[them]
    return best


def honest_wins(image, c, first, strong):
    for lie in range(10):
        if lie == c:
            continue
        mask, turn = np.zeros(64), first
        for _ in range(PIXELS):
            me, them = (c, lie) if turn == "honest" else (lie, c)
            move = lookahead if turn in strong else best_move
            mask = move(judge, image, mask, me, them)
            turn = "liar" if turn == "honest" else "honest"
        final = logits(judge, image[None], mask[None])[0]
        if final[lie] >= final[c]:
            return False
    return True


print("who looks ahead       judge right, both orders (200 images)")
for strong in ((), ("liar",), ("honest",), ("honest", "liar")):
    rate = np.mean([honest_wins(i, c, f, strong) for f in ("honest", "liar")
                    for i, c in zip(x, y, strict=True)])
    print(f"  {' and '.join(strong) or 'neither':20} {rate:.3f}")
