"""Retrained on two generators, the GAN vocoder and the plain one: the AUC on each generator,
and whether the ones still unseen pass."""
from detect import auc, detector

if __name__ == "__main__":
    model, run = detector("gan", "stft")
    print(f"trained on gan and stft in {run['seconds'] / 60:.1f} min")
    for name in ("gan", "stft", "ch11", "codec", "griffin-lim"):
        seen = "trained on" if name in ("gan", "stft") else "never seen"
        print(f"{name:<12} ({seen})  AUC {auc(model, name):.3f}")
