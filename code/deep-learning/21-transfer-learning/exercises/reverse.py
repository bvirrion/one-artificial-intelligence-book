"""Exercise 7: the other direction. Pretrain on classes 5-9 on the canvas, transfer to classes 0-4."""
import torch
from lab.images import load_fashion, on_canvas
from lab.nets import small_resnet
from tl_steps import setup
from torch.nn import functional as F

names = setup()
train = names["train"]
train_x, train_y, test_x, test_y = load_fashion()
source, target, target_test = train_y >= 5, train_y < 5, test_y < 5
sx = on_canvas(train_x[source], 40, seed=1)
mean, std = sx.mean(), sx.std()
torch.manual_seed(0)
model = small_resnet(1, num_classes=5)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2 * (int(source.sum()) // 64 + 1))
g = torch.Generator().manual_seed(0)
sx, sy = (sx - mean) / std, train_y[source] - 5
for _ in range(2):  # the recipe of source_task.py, with the classes swapped
    for batch in torch.randperm(len(sy), generator=g).split(64):
        loss = F.cross_entropy(model(sx[batch]), sy[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
weights = {k: v for k, v in model.state_dict().items() if not k.startswith("8.")}
order = torch.randperm(int(target.sum()), generator=torch.Generator().manual_seed(0))[:1000]
x = (on_canvas(train_x[target][order], 40, seed=3) - mean) / std
y = train_y[target][order]
names["test_x"] = (on_canvas(test_x[target_test], 40, seed=4) - mean) / std  # train() scores on these
names["test_y"] = test_y[target_test]
torch.manual_seed(0)
model = small_resnet(1, num_classes=5)
model.load_state_dict(weights, strict=False)
groups = [{"params": model[-1].parameters(), "lr": 1e-2}, {"params": model[:-1].parameters(), "lr": 1e-4}]
print(f"classes 5-9 -> 0-4, fine-tuned on 1000 labels: {train(model, torch.optim.Adam(groups), x, y):.3f}")
torch.manual_seed(0)
model = small_resnet(1, num_classes=5)
print(f"classes 0-4 from scratch, same budget:          "
      f"{train(model, torch.optim.Adam(model.parameters(), lr=1e-3), x, y):.3f}")
