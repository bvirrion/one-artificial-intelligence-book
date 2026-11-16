"""Exercise 6: how much of the objectness loss the easy negatives carry, under cross-entropy and
under the focal loss, on the trained detector's anchors."""
import _load  # noqa: F401
import torch
from detector import anchors, data, objectness_loss, targets, trained
from lab.detscenes import images

model, (train, _), a = trained(), data(), anchors()
classes, _ = targets(train[:500], a)
with torch.no_grad():
    obj, _, _ = model(torch.tensor(images(train[:500])))
pos, neg = classes > 0, classes == 0
p = torch.sigmoid(obj)
easy = neg & (p < 0.1)
print(f"{easy.sum().item()} easy negatives (p < 0.1), {(neg & ~easy).sum().item()} other negatives,"
      f" {pos.sum().item()} positives")
shares = {}
for focal in (False, True):
    loss = objectness_loss(obj, pos, focal=focal)
    total = loss[pos | neg].sum()
    shares[focal] = (loss[easy].sum() / total).item()
    print(f"{'focal' if focal else 'cross-entropy':>13}: easy negatives carry"
          f" {loss[easy].sum() / total:.1%} of the loss, positives {loss[pos].sum() / total:.1%}")
for pt in (0.9, 0.99):
    print(f"p_true = {pt}: focal factor (1 - p)^2 = {(1 - pt) ** 2:.4f}")
k = 100_000 / 192                                      # a 100k-anchor detector, same mix of anchors
for focal, share in shares.items():
    print(f"{'focal' if focal else 'cross-entropy':>13}: scaled {k:.0f} times, easy negatives"
          f" would carry {share * k / (share * k + 1 - share):.1%}")
