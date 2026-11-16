from s04_train import SCHEDULE
from s06_cfg import measure


class Thresholded:
    """dynamic thresholding of the predicted clean image, percentile 0.995"""

    def __init__(self, net, percentile=0.995):
        self.net, self.percentile = net, percentile

    def __call__(self, x, t, cond=None):
        v = self.net(x, t, cond)
        k = (t * SCHEDULE.T).round().long()
        a = SCHEDULE.alpha_bar[k].float().sqrt().view(-1, 1, 1, 1)
        s = (1 - a ** 2).sqrt()
        x0 = a * x - s * v  # the clean image this v implies
        bound = x0.abs().flatten(1).quantile(self.percentile, dim=1).clamp(min=1)
        bound = bound.view(-1, 1, 1, 1)
        x0 = x0.clamp(-bound, bound) / bound  # clip at the percentile, rescale into [-1, 1]
        return (a * x - x0) / s  # the v that implies the thresholded image


if __name__ == "__main__":
    print("scale  threshold   all  place  spread (px)  saturated")
    for scale in (3.0, 5.0, 10.0):
        for wrap in (None, Thresholded):
            p, spread, saturated = measure(scale, wrap=wrap)
            print(f"{scale:5.1f}  {'yes' if wrap else 'no':>9}  {p['all']:.3f}"
                  f"  {p['place']:.3f}  {spread:11.2f}  {saturated:9.3f}")
