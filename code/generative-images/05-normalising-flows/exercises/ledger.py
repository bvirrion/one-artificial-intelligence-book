"""Weekend problem: what the checkerboard flow pays for its likelihood on 8x8 digits."""
import time

import _path  # noqa: F401
import torch
from lab.toy2d import mixture, modes_covered
from s06_stack import Flow, fit
from s09_dequant import LEVELS, bits_per_dim, digit_vectors
from s10_images import train_image_flow


def timed(fn, repeats=5):
    fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1000


flow = train_image_flow()
_, v = digit_vectors()
x = ((v[:64] + 0.5) / LEVELS).view(-1, 1, 8, 8)
with torch.no_grad():
    u = torch.rand(v.shape, generator=torch.Generator().manual_seed(1))
    bpd = bits_per_dim(flow.log_prob(((v + u) / LEVELS).view(-1, 1, 8, 8)).mean())
    score = timed(lambda: flow.log_prob(x))
    draw = timed(lambda: flow.sample(64, torch.Generator().manual_seed(0)))
print(f"flow: {bpd:.3f} bits per pixel, {sum(p.numel() for p in flow.parameters())} parameters")
print(f"64 digits: scoring {score:.1f} ms (1 pass), sampling {draw:.1f} ms (1 pass)")
mix = mixture("ring8")
for layers in (8, 32):
    ring = fit(Flow(layers=layers), mix.sample(4000, torch.Generator().manual_seed(0)))
    with torch.no_grad():
        q = modes_covered(ring.sample(20000, torch.Generator().manual_seed(2)), mix)["quality"]
    print(f"ring, {layers} layers: {sum(p.numel() for p in ring.parameters())} parameters,"
          f" {1 - q:.3f} of samples off the clusters (data: 0.011)")
