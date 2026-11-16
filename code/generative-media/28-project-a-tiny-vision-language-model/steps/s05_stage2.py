"""Stage 2: from stage 1, the projector and LoRA adapters learn to answer questions; four rows
of each batch of 32 come with no image and the reply that says so, and each step also replays
16 of Book 9's conversations, text only."""
from common import FEATURES, QAS
from tiny import answer, load

if __name__ == "__main__":
    model, tok, run = load("stage2")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    print("loss", ", ".join(f"{loss:.2f} at {step}" for step, loss in run["log"][1::3]))
    qs = [(i, q, a) for i in range(3) for _, q, a in QAS[i]][:8]
    said = answer(model, tok, FEATURES[[i for i, *_ in qs]], [q for _, q, _ in qs])
    for (_, q, a), s in zip(qs, said, strict=True):
        print(f"  {q:<52} {s:<10} {'ok' if s == a else 'true: ' + a}")
    print("  no image:", repr(answer(model, tok, FEATURES[:1], [qs[0][1]], image=False)[0]))
