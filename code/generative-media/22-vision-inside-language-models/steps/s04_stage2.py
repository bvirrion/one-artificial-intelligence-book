"""Stage 2 (cached run): from stage 1, LoRA of rank 8 on the assistant's attention, trained
with the projector on question-and-answer turns about the images, 600 steps of 32, the loss
on the answers only. What trains, the loss, and a few answers about a test scene."""
from common import FEATURES, TURNS
from lab import vlm

if __name__ == "__main__":
    _, _, params = vlm.build("stage2")
    print(f"trainable: {sum(p.numel() for p in params):,d} parameters"
          " (projector and adapters)")
    model, tok, run = vlm.vlm("stage2")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    print("loss " + ", ".join(f"{loss:.2f} at {s}" for s, loss in run["log"][1::3]))
    for i in (0, 1):
        qs, truth = zip(*TURNS[i], strict=True)
        said = vlm.answer(model, tok, FEATURES[[i] * len(qs)], list(qs))
        for q, s, t in zip(qs, said, truth, strict=True):
            print(f"  {q:<52} {s:<10} {'ok' if s == t else 'true: ' + t}")
