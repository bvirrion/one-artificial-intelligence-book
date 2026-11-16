from lab.genmetrics import fid_from_features, precision_recall
from lab.genzoo import scenes_classifier
from s01_acceptance import acceptance, report
from s02_data import TRAIN, VAL
from s05_train import SCHEDULE, STEPS, trained
from s06_guidance import samples


def card(images):
    """The measurement card: the acceptance test plus distances on the scene classifier."""
    net = scenes_classifier()
    real, fake = net.embed(TRAIN.images[:2000], 3), net.embed(images, 3)
    held = net.embed(VAL.images, 3)
    p, r = precision_recall(real, fake)
    return {"Frechet, samples": fid_from_features(real, fake),
            "Frechet, real val": fid_from_features(real, held), "precision": p, "recall": r}


if __name__ == "__main__":
    images = samples(3.0, 25)
    report("the model, scale 3, 25 steps", *acceptance(
        images, VAL.captions, TRAIN.images, float(SCHEDULE.snr()[-1])))
    for k, v in card(images).items():
        print(f"  {k:17} {v:.3f}")
    size = sum(p.numel() for p in trained()[0].parameters())
    print(f"  model: {size:,} parameters, {STEPS:,} steps of 64 scenes, EMA 0.999;"
          f" 50 calls a sample")
