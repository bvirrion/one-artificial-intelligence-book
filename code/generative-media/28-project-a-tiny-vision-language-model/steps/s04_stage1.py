"""Stage 1: the projector alone learns to turn image vectors into words the assistant can use,
on 20,000 scenes and their captions; everything else stays frozen."""
from common import FEATURES, TEST
from tiny import answer, load

if __name__ == "__main__":
    model, tok, run = load("stage1")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    print("loss", ", ".join(f"{loss:.2f} at {step}" for step, loss in run["log"][::2]))
    said = answer(model, tok, FEATURES[:4], ["describe the image."] * 4)
    for s, true in zip(said, TEST.captions[:4], strict=True):
        print(f"  {s:<44} true: {true}")
