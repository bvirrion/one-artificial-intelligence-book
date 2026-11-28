"""How large a loss difference does a harmless reordering make? The baseline's attention with
the scale applied to the queries before the product instead of to the scores after it: the same
mathematics, another rounding. The largest difference over 200 steps calibrates the margin."""
import common  # noqa: F401
from lab.gpt import CausalSelfAttention
from project import Setup, losses
from s06_attention import with_attention


class ScaledFirst(CausalSelfAttention):
    def forward(self, x):
        B, T, d = x.shape
        q = self.split(self.query(x)) / self.head_d**0.5  # scale first
        k, v = self.split(self.key(x)), self.split(self.value(x))
        scores = (q @ k.transpose(-2, -1)).masked_fill(self.future[:T, :T], float("-inf"))
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))


base = losses(Setup())
for name, setup in (("scale before the product", with_attention(ScaledFirst)),):
    other = losses(setup)
    diffs = [abs(a - b) for a, b in zip(base, other, strict=True)]
    first = next((i for i, d in enumerate(diffs) if d), None)
    print(f"{name}: largest |difference| {max(diffs):.1e}, first nonzero at step "
          f"{first + 1 if first is not None else 'none'}, at step 200 {diffs[-1]:.1e}")
