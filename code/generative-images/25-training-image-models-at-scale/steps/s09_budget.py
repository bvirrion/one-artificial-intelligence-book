import torch
from s01_ema import network
from torch.utils.flop_counter import FlopCounterMode


@torch.no_grad()
def flops_per_step(size, batch=128):
    """Training FLOPs of one step of `batch` images: three times the forward pass."""
    with FlopCounterMode(display=False) as counter:
        network()(torch.zeros(1, 1, size, size), torch.zeros(1))  # one image, then scaled
    return 3 * batch * counter.get_total_flops()


if __name__ == "__main__":
    f8, f16 = flops_per_step(8), flops_per_step(16)
    print(f"one step: {f8:.2e} FLOPs at 8 x 8, {f16:.2e} at 16 x 16 (ratio {f16 / f8:.2f})")
    runs = {"plain, 3,000 steps": 3000 * f16, "staged": 2000 * f8 + 2500 * f16}
    for name, total in runs.items():
        print(f"{name:18}: {total:.2e} FLOPs")
    f64 = flops_per_step(64)
    print(f"the same network at 64 x 64: {f64:.2e} per step, {f64 / f16:.1f} times 16 x 16;"
          f" 100,000 steps {1e5 * f64:.1e} FLOPs")
