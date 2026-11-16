"""Crops of one scene on both sides of the split: a U-Net trained on 512 crops of 80 larger
scenes, tested on the other 128, split at random or by scene, and also on crops of 40 scenes
neither split has seen; five seeds each (trained once, then read from the cache)."""
import numpy as np
from lab.detscenes import images
from segnets import class_map, fresh_crops, leak_data, mean_iou, predict, trained

fresh = fresh_crops()
for split in ("crops", "scenes"):
    train, test = leak_data(split)
    shared = np.mean([c.scene in {t.scene for t in train} for c in test])
    scores = []
    for seed in range(5):
        model = trained("unet", split=split, seed=seed)
        scores.append([mean_iou(predict(model, images(crops)),
                                np.stack([class_map(c) for c in crops]))[0]
                       for crops in (test, fresh)])
    test_iou, fresh_iou = np.array(scores).T
    gap = np.sort(test_iou - fresh_iou)
    print(f"split by {split}: {shared:.0%} of test crops come from a training scene")
    print(f"  median mean IoU: test split {np.median(test_iou):.3f},"
          f" fresh scenes {np.median(fresh_iou):.3f}")
    print(f"  test minus fresh, lowest / median / highest: {gap[0]:+.3f} / {gap[2]:+.3f} /"
          f" {gap[4]:+.3f}")
