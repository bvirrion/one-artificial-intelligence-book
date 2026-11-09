import torch
from lab.images import FASHION_CLASSES, load_fashion, on_canvas

train_x, train_y, test_x, test_y = load_fashion()
source, target = train_y < 5, train_y >= 5  # two tasks with no class in common
print("source task:", ", ".join(FASHION_CLASSES[:5]), f"- {source.sum()} training images")
print("target task:", ", ".join(FASHION_CLASSES[5:]), f"- {target.sum()} training images")
g = torch.Generator().manual_seed(0)
order = torch.randperm(int(target.sum()), generator=g)  # fixed: the first n are the labelled
for n in (30, 100, 1000):
    counts = torch.bincount(train_y[target][order[:n]] - 5, minlength=5)
    print(f"the first {n:4d} target images, per class: {counts.tolist()}")
print(f"target test images: {(test_y >= 5).sum()}")
x = on_canvas(train_x[:3], 40, seed=1)  # each item pasted at a random place on 40 x 40
for image in x:
    rows, cols = image[0].sum(1).nonzero(), image[0].sum(0).nonzero()  # where the item is
    print(f"an item in rows {rows.min()}-{rows.max()}, columns {cols.min()}-{cols.max()}")
