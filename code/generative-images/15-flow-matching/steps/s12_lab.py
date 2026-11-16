import torch
from lab.flowmatch import fm_loss, ode_sample
from s04_cfm import RING, cfm_loss, trained
from s07_sample import sample

if __name__ == "__main__":
    model, _ = trained()
    x0 = RING.sample(512, torch.Generator().manual_seed(5))
    with torch.no_grad():
        ours = cfm_loss(model, x0, torch.Generator().manual_seed(6))
        lab = fm_loss(model, x0, torch.Generator().manual_seed(6))
    print(f"loss, ours {float(ours):.6f}, lab.flowmatch.fm_loss {float(lab):.6f}")
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    for method, steps in (("euler", 20), ("heun", 10)):
        a = sample(model, noise, steps, heun=method == "heun")
        b = ode_sample(model, noise.shape, None, steps=steps, method=method, x_init=noise)
        print(f"{method:5s}, {steps} steps: largest gap to lab.flowmatch.ode_sample"
              f" {float((a - b).abs().max()):.1e}")
