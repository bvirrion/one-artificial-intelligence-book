import s01_ema
import torch
from lab.gentrain import EMA
from s01_ema import TRAIN_X, fid, load, sample, train


class InvertedEMA(EMA):
    """The bug: w_ema <- (1 - decay) w_ema + decay w, so the copy follows the raw weights."""

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters(), strict=True):
            e.mul_(1 - self.decay).add_(p.detach(), alpha=self.decay)


if __name__ == "__main__":
    right = train("plain", TRAIN_X, 3000)[3000]
    s01_ema.EMA = InvertedEMA  # the same run, with the bug in every EMA
    wrong = train("inverted", TRAIN_X, 3000)[3000]
    same = all(torch.equal(right[0][k], wrong[0][k]) for k in right[0])
    print(f"step 3,000; raw weights identical in the two runs: {same}")
    gap = max(float((wrong[100][k] - wrong[0][k]).abs().max()) for k in wrong[0])
    print(f"inverted EMA against raw weights: largest difference {gap:.1e}")
    for name, w in (("raw weights", right[0]), ("EMA, half-life 100", right[100]),
                    ("inverted EMA, 100", wrong[100])):
        print(f"{name:19}: FID {fid(sample(load(w))):5.1f}")
