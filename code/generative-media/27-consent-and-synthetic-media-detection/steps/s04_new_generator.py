"""The same detector on generators it never saw: chapter 11's vocoder, chapter 10's vocoder
before its GAN stage, chapter 23's speech codec, and Griffin-Lim."""
from detect import auc, detector

if __name__ == "__main__":
    model, _ = detector("gan")
    for name in ("gan", "ch11", "stft", "codec", "griffin-lim"):
        seen = "trained on" if name == "gan" else "never seen"
        print(f"{name:<12} ({seen})  AUC {auc(model, name):.3f}")
