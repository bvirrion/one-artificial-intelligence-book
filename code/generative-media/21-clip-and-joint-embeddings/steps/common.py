"""Chapter 21's shared measures: test pairs from held-out attribute combinations and from seen
ones, recall at k both ways, and zero-shot classification by class prompts."""
import torch
from lab import clip_small, scenes

SEEN = scenes.make_scenes(1000, 21_500, exclude=clip_small.HELD_OUT)
UNSEEN = scenes.make_scenes(1000, 21_501, only=clip_small.HELD_OUT)


@torch.no_grad()
def recall(model, data, ks=(1, 5)):
    """Image-to-text and text-to-image recall at k in %, over the whole set as candidates;
    a caption shared by two images counts as a hit for either."""
    img, txt = model.embed_images(data.images), model.embed_texts(data.captions)
    sim = img @ txt.T
    same = torch.tensor([[a == b for b in data.captions] for a in data.captions])
    out = {}
    for name, s in (("i2t", sim), ("t2i", sim.T)):
        top = s.topk(max(ks), 1).indices
        for k in ks:
            out[f"{name}@{k}"] = 100 * float(same.gather(1, top[:, :k]).any(1).float().mean())
    return out


@torch.no_grad()
def zero_shot(model, data, kind, template):
    """Accuracy in % of naming the shape or colour of one-object scenes by the nearest of the
    class prompts template.format(word)."""
    words = scenes.SHAPES if kind == "shape" else tuple(scenes.COLOURS)
    prompts = model.embed_texts([template.format(w) for w in words])
    one = [i for i, o in enumerate(data.objects) if len(o) == 1]
    truth = torch.tensor([words.index(getattr(data.objects[i][0], kind)) for i in one])
    guess = (model.embed_images(data.images[one]) @ prompts.T).argmax(1)
    return 100 * float((guess == truth).float().mean())
