"""Depth from one image: the U-Net of depthnet.py trained with an L1 loss on 4,000 rooms;
its relative error on 300 new rooms, by distance."""
from depthnet import abs_rel, data, predict, trained

model = trained(loss="l1")
ims, truth = data(300, seed=2)
pred = predict(model, ims)
print(f"trained in {model.seconds / 60:.1f} minutes;"
      f" mean relative error {abs_rel(pred, truth):.3f}")
for lo, hi in ((1.5, 3), (3, 5), (5, 7), (7, 10)):
    m = (truth >= lo) & (truth < hi)
    print(f"pixels {lo}-{hi} m away: relative error {abs_rel(pred[m], truth[m]):.3f}")
