"""Weekend problem: an audit. A model sorts generated product photos (16 x 16 shapes, four
classes); one supplier ships only discs and stamps its photos with a watermark, the two top-left
pixels set to white, on 80 % of the training discs. Maps by hand, completeness, the cascade and
the intervention. The model trains in the script, about half a minute."""
import _load  # noqa: F401
import torch
import torch.nn.functional as F
from explain import gradcam, gradient, integrated, randomised, rank, smoothgrad, summary
from lab import nets
from lab.images import SHAPES, make_shapes

DISC = SHAPES.index("disc")
torch.set_num_threads(1)


def stamp(x):
    x = x.clone()
    x[..., 0, :2] = 1.0
    return x


print("Part I: S(x) = 2 x1 - x2 + 0.5 x3 at x = (1, 0.5, 0)")
w, x = torch.tensor([2.0, -1.0, 0.5]), torch.tensor([1.0, 0.5, 0.0])
print(f"  gradient {w.tolist()}, gradient x input {(w * x).tolist()}, S(x) - S(0) = {w @ x:.1f}")

tx, ty = make_shapes(4000, seed=1)
torch.manual_seed(0)
supplier = (ty == DISC) & (torch.rand(len(ty)) < 0.8)
tx = torch.where(supplier[:, None, None, None], stamp(tx), tx)
model = nets.small_cnn(1, 4, width=8, size=16)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for _ in range(4):
    for idx in torch.randperm(len(tx)).split(64):
        loss = F.cross_entropy(model(tx[idx]), ty[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
model.eval()
vx, vy = make_shapes(1000, seed=2)
with torch.no_grad():
    print(f"test accuracy, no watermark anywhere: {(model(vx).argmax(1) == vy).float().mean():.3f}")

print("Part II: completeness of integrated gradients from black, 50 steps, 100 test images")
x, c = vx[:100], model(vx[:100]).argmax(1)
with torch.no_grad():
    change = (model(x) - model(torch.zeros_like(x))).gather(1, c[:, None])[:, 0]
for name, m in [("trained", model), ("fully re-initialised", randomised(model, 3))]:
    with torch.no_grad():
        change = (m(x) - m(torch.zeros_like(x))).gather(1, c[:, None])[:, 0]
    total = integrated(m, x, c).sum((1, 2, 3))
    print(f"  {name}: largest error {((total - change).abs() / change.abs()).max():.2%}")

print("Part III: rank correlation with the trained model's maps, layers re-initialised 0 to 3")
methods = {"gradient": gradient, "SmoothGrad": smoothgrad, "integrated": integrated,
           "Grad-CAM": gradcam}
for name, method in methods.items():
    ref = method(model, x, c)
    row = [summary(rank(method(randomised(model, k), x, c), ref)) for k in range(4)]
    print(f"  {name:>10}: {'  '.join(row)}")

print("Part IV: the intervention")
discs, others = vx[vy == DISC], vx[vy != DISC]
with torch.no_grad():
    for name, z in [("discs, no watermark", discs), ("discs, watermarked", stamp(discs))]:
        print(f"  {name:>21}: called a disc {(model(z).argmax(1) == DISC).float().mean():.3f}")
    print(f"  {'others, watermarked':>21}: called a disc"
          f" {(model(stamp(others)).argmax(1) == DISC).float().mean():.3f}")
x = stamp(discs[:100])
c = torch.full((len(x),), DISC)
for name, method in methods.items():
    m = method(model, x, c).abs()
    share = m[..., 0, :2].sum((1, 2)) / m.sum((1, 2, 3)).clamp(min=1e-12)
    print(f"  {name:>10}: share of the map on the watermark {share.mean():.3f} (2 of 256 pixels)")
