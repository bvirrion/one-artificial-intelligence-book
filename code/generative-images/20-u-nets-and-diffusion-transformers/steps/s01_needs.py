import torch
import torch.nn.functional as F
from lab.diffusion import predict_x0, q_sample
from lab.images import load_fashion
from s02_down_up import CH18  # noqa: F401  (puts chapter 18's steps on the path)
from s05_planted import rescaled  # chapter 18
from s08_fix import fixed  # chapter 18: the pixel U-Net, 6,000 steps

STEPS = (95, 75, 50, 25, 10, 3)


def coarse(x, f=7):
    """The image averaged over f x f blocks and spread back: its layout, without detail."""
    return F.interpolate(F.avg_pool2d(x, f), scale_factor=float(f))


def errors(model, schedule, x0, k):
    """Squared error of the clean image the model implies at step k: layout, then detail."""
    g = torch.Generator().manual_seed(k)
    kk = torch.full((len(x0),), k)
    xk = q_sample(schedule, x0, kk, torch.randn(x0.shape, generator=g))
    with torch.no_grad():
        guess = predict_x0(schedule, xk, kk, model(xk, kk / schedule.T), "v")
    err = guess - x0
    layout = coarse(err)
    return float((layout ** 2).mean()), float(((err - layout) ** 2).mean())


if __name__ == "__main__":
    model, s = fixed()[0], rescaled(100)
    x0 = load_fashion()[2][:500] * 2 - 1
    print("step  SNR       layout error  detail error  detail share")
    for k in STEPS:
        layout, detail = errors(model, s, x0, k)
        print(f"{k:4}  {float(s.snr()[k]):8.2e}  {layout:12.4f}  {detail:12.4f}"
              f"  {detail / (layout + detail):12.2f}")
