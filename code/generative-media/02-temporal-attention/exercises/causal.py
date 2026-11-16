"""Exercise 4: a temporal block that sees only earlier frames, checked by perturbing a later one."""
import torch
from lab.videogen import TemporalBlock


class CausalTemporalBlock(TemporalBlock):
    def forward(self, h, frames):
        BF, N, d = h.shape
        x = h.view(BF // frames, frames, N, d).transpose(1, 2).reshape(-1, frames, d)
        q = self.norm(x) + (self.pos[:frames] if self.position else 0)
        mask = torch.ones(frames, frames, dtype=torch.bool).tril()  # True: may attend
        x = x + self.attn(q, q, q, mask)[0]
        return x.view(BF // frames, N, frames, d).transpose(1, 2).reshape(BF, N, d)


torch.manual_seed(0)
B, F, N, d = 2, 8, 4, 32
for cls in (TemporalBlock, CausalTemporalBlock):
    block = cls(d, 4, zero_init=False)
    h = torch.randn(B * F, N, d)
    h2 = h.clone()
    h2.view(B, F, N, d)[:, 5] += torch.randn(B, N, d)  # change frame 5 only
    diff = (block(h2, F) - block(h, F)).view(B, F, N, d).abs().amax(dim=(0, 2, 3))
    print(f"{cls.__name__:20} change per frame: " + " ".join(f"{v:.2f}" for v in diff.tolist()))
