import torch
from lab.flowmatch import ode_sample, straightness
from lab.toy2d import velocity_oracle
from s01_one_step import RING, flow

if __name__ == "__main__":
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(4))
    for name, v in (("trained flow", flow()), ("exact field ", velocity_oracle(RING))):
        s = float(straightness(v, noise).mean())
        far = ode_sample(v, None, None, 100, x_init=noise)
        one = ode_sample(v, None, None, 1, x_init=noise)
        miss = float(((one - far) ** 2).mean())
        print(f"{name}: straightness {s:.4f}, one Euler step misses by {miss:.4f}")
