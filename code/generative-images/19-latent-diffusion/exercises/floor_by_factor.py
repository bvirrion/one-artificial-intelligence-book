"""Weekend problem: a first stage that needs no training, averaging f x f blocks and
spreading them back, as a stand-in for compression by f. Its rebuilds' scores bound what a
latent model on such a first stage can reach."""
import _path  # noqa: F401
import torch.nn.functional as F
from lab.images import load_fashion
from s04_unscaled import judge, line

x = load_fashion()[2][:1000]
for f in (1, 2, 4, 7, 14):
    small = F.avg_pool2d(x, f)
    rebuilt = F.interpolate(small, scale_factor=f, mode="bilinear", align_corners=False)
    print(line(f"f = {f:2}, {small[0].numel():3} numbers", judge(rebuilt)))
