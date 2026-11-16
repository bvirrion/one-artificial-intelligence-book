"""The same questions with a blank image, the background only: accuracy by kind, and how sure
the model is of the first word of its answer, with the image and without it."""
import torch
from common import BLANK, FEATURES, accuracy, questions, show
from lab import vlm


@torch.no_grad()
def sureness(model, tok, features, qs):
    """Mean probability, in %, of the first token of the greedy answer."""
    probs = []
    for (i, _, q, _) in qs:
        ids = vlm.vlm_prompt(tok, q)[0]
        logits = model(torch.tensor([ids]), features[i][None])[0, -1]
        probs.append(float(logits.softmax(-1).max()))
    return 100 * sum(probs) / len(probs)


if __name__ == "__main__":
    model, tok, _ = vlm.vlm("stage2")
    for label, features in (("with the image", FEATURES), ("blank image", BLANK)):
        print(f"{label:<15}", end="")
        show(accuracy(model, tok, features))
    qs = questions(("colour", "shape", "where"))[:300]
    seen, blind = sureness(model, tok, FEATURES, qs), sureness(model, tok, BLANK, qs)
    print(f"first word of colour, shape and where answers: {seen:.1f}% sure with the image,"
          f" {blind:.1f}% with a blank one")
    ex = questions(("exists",))
    replies = vlm.answer(model, tok, FEATURES[[i for i, *_ in ex]], [q for _, _, q, _ in ex])
    print(f"exists: {sum(a == 'no' for *_, a in ex)} of {len(ex)} true answers are 'no';"
          f" the model says 'no' {sum(r == 'no' for r in replies)} times, with the image")
    said = vlm.answer(model, tok, BLANK[:3], [q for _, _, q, _ in qs[:3]])
    print("blank:", "; ".join(f"{q} {s}" for (_, _, q, _), s in zip(qs, said, strict=False)))
