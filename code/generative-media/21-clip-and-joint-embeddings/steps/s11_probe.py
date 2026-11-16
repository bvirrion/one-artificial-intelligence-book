"""Zero-shot against a linear probe: shape and colour of held-out combinations, named by class
prompts, against a logistic regression on the frozen CLIP image features fitted on 100 labelled
one-object scenes, and on the class token of chapter 20's supervised ViT."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from common import SEEN, UNSEEN, zero_shot
from lab import clip_small, scenes

CH20 = Path(__file__).resolve().parents[2] / "20-vision-transformers" / "steps"
sys.path.insert(0, str(CH20))
import runs  # noqa: E402


def probe(features, labels, test_features, test_labels, steps=300):
    """Accuracy in % of a linear map fitted on (features, labels)."""
    torch.manual_seed(0)
    head = torch.nn.Linear(features.shape[1], int(labels.max()) + 1)
    opt = torch.optim.Adam(head.parameters(), 1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(head(features), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return 100 * float((head(test_features).argmax(1) == test_labels).float().mean())


if __name__ == "__main__":
    clip = clip_small.clip_model("learned")[0]
    vit = runs.load("vit", 20_000)[0].vit
    few = scenes.make_scenes(100, 21_502, objects=(1, 1), exclude=clip_small.HELD_OUT)
    encoders = (("CLIP image encoder", lambda x: clip.embed_images(x)),
                ("chapter 20's ViT", lambda x: F.normalize(vit.features(x)[:, 0], dim=1)))
    print(" " * 38 + "shape, seen  held out  colour, seen  held out")
    zs = [zero_shot(clip, d, k, "a {}") for k in ("shape", "colour") for d in (SEEN, UNSEEN)]
    print("zero-shot, 'a {}'                    " + "".join(f"{a:9.1f}%" for a in zs))
    for label, enc in encoders:
        accs = []
        for kind, words in (("shape", scenes.SHAPES), ("colour", tuple(scenes.COLOURS))):
            y = torch.tensor([words.index(getattr(o[0], kind)) for o in few.objects])
            for data in (SEEN, UNSEEN):
                test = [o[0] for o in data.objects if len(o) == 1]
                yt = torch.tensor([words.index(getattr(o, kind)) for o in test])
                with torch.no_grad():
                    one = [len(o) == 1 for o in data.objects]
                    a, b = enc(few.images), enc(data.images[torch.tensor(one)])
                accs.append(probe(a, y, b, yt))
        print(f"probe, 100 labels, {label:<18}" + "".join(f"{a:9.1f}%" for a in accs))
