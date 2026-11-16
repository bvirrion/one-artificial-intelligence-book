"""PointNet: the same MLP on every point, then the maximum of each feature over the
points, then a classifier. Shuffled points give the same features in another order, and
the maximum does not depend on order."""
import torch
from pointnets import accuracy, trained
from shapes import clouds, shuffled

model = trained(net="pointnet", pool="max")
x, y = clouds(500, seed=2)
print(f"trained in {model.seconds:.0f} s;"
      f" {sum(p.numel() for p in model.parameters())} weights")
print(f"points in height order: accuracy {accuracy(model, x, y):.3f}")
print(f"the same points shuffled: accuracy {accuracy(model, shuffled(x), y):.3f}")
with torch.no_grad():
    a, b = model(torch.tensor(x[:50])), model(torch.tensor(shuffled(x[:50])))
print(f"largest difference between the logits of a cloud and of its shuffle:"
      f" {(a - b).abs().max():.1e}")
