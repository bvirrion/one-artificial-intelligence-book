"""Exercise 4: zero-shot shape on held-out combinations with each of the three wordings of
s07, and with the mean of the three prompt embeddings of each class, normalised."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from common import UNSEEN, zero_shot  # noqa: E402
from lab import clip_small, scenes  # noqa: E402
from s07_prompt_wording import TEMPLATES  # noqa: E402

if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    for t in TEMPLATES:
        print(f"{t!r:<27}  {zero_shot(model, UNSEEN, 'shape', t):5.1f}%")
    one = [i for i, o in enumerate(UNSEEN.objects) if len(o) == 1]
    truth = torch.tensor([scenes.SHAPES.index(UNSEEN.objects[i][0].shape) for i in one])
    with torch.no_grad():
        prompts = torch.stack([model.embed_texts([t.format(w) for w in scenes.SHAPES])
                               for t in TEMPLATES]).mean(0)
        guess = (model.embed_images(UNSEEN.images[one]) @ F.normalize(prompts, dim=1).T)
    acc = 100 * float((guess.argmax(1) == truth).float().mean())
    print(f"{'mean of the three':<27}  {acc:5.1f}%")
