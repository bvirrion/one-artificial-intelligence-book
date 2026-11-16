"""Exercise 5: the ViT trained on 20,000 scenes, frozen, read two ways by a new linear head
fitted on 5,000 other scenes: the class token, and the mean of the 64 patch tokens."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import runs  # noqa: E402


def fit(features, labels, steps=500):
    torch.manual_seed(0)
    head = torch.nn.Linear(features.shape[1], sum(runs.SIZES))
    opt = torch.optim.Adam(head.parameters(), 1e-2)
    for _ in range(steps):
        loss = runs.loss_of(list(head(features).split(runs.SIZES, 1)), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


if __name__ == "__main__":
    model = runs.load("vit", 20_000)[0]
    x, y = runs.data(5000, runs.TRAIN_SEED + 7)
    with torch.no_grad():
        train, test = model.vit.features(x), model.vit.features(runs.TEST[0])
    print("read by         " + "  ".join(f"{k:>8}" for k in runs.KINDS))
    for label, pick in (("class token", lambda f: f[:, 0]), ("mean of patches",
                                                             lambda f: f[:, 1:].mean(1))):
        head = fit(F.normalize(pick(train), dim=1), y)
        with torch.no_grad():
            logits = list(head(F.normalize(pick(test), dim=1)).split(runs.SIZES, 1))
        acc = [100 * float((z.argmax(1) == runs.TEST[1][:, i])[runs.TEST[1][:, i] >= 0]
                           .float().mean()) for i, z in enumerate(logits)]
        print(f"{label:<15} " + "  ".join(f"{a:7.1f}%" for a in acc))
