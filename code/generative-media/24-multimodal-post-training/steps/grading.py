"""Chapter 24's two graders of a model's answers to the balanced probe. The text grader
reads the question and the answer, never the picture: it scores an answer by its probability
under the eager model given a blank image. The image grader reads the scene record."""
import torch
from lab import scenes, vlm
from post import logp, probe_items

FEATS, ITEMS = probe_items()
BLANK = vlm.encode(scenes.render([])[None]).expand(len(FEATS), -1, -1)
MODELS = ("stage2", "eager", "dpo-absent", "dpo-balanced", "dpo-nll")


def replies(model, tok):
    return vlm.answer(model, tok, FEATS[[i for i, *_ in ITEMS]], [q for _, q, _, _ in ITEMS])


@torch.no_grad()
def text_scores(grader, tok, said):
    """The text grader's log-probability of each answer, without the image."""
    rows = [(q, s) for (_, q, _, _), s in zip(ITEMS, said, strict=True)]
    idx = [i for i, *_ in ITEMS]
    return torch.cat([logp(grader, tok, BLANK[idx[j:j + 200]], rows[j:j + 200])
                      for j in range(0, len(rows), 200)])


def image_scores(said):
    """1 where the answer is the scene record's, 0 elsewhere."""
    return torch.tensor([float(s == a) for (_, _, a, _), s in zip(ITEMS, said, strict=True)])
