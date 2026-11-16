import copy

import torch
from lab.attention import MultiHeadAttention
from lab.denoisers import Context, CrossAttention
from lab.images import SHAPES
from lab.lora import ATTENTION, LoRALinear
from lab.scenes import BACKGROUND, COLOURS, VOCAB, make_scenes
from s01_layout import MAP_CHANNELS  # noqa: F401  (puts chapter 21 on the path)
from s02_text_model import captions_to_context  # chapter 21
from s04_train import trained  # chapter 21
from torch import nn

TEAL, WORDS = (0.05, 0.50, 0.50), VOCAB + ("teal",)  # a colour and a word the model never saw


def teal_scenes(n, seed):
    """One-object scenes drawn in cyan, then repainted teal; captions say teal."""
    s = make_scenes(n, seed, objects=(1,), only=[("cyan", shape) for shape in SHAPES])
    bg, cyan = (torch.tensor(c).view(1, 3, 1, 1) for c in (BACKGROUND, COLOURS["cyan"]))
    cover = ((s.images - bg) / (cyan - bg)).mean(1, keepdim=True).clamp(0, 1)
    return bg + cover * (torch.tensor(TEAL).view(1, 3, 1, 1) - bg), \
        [c.replace("cyan", "teal") for c in s.captions]


def context(captions, length=12):
    """Captions -> a Context of word ids, with "teal" as one new id."""
    ids = torch.zeros(len(captions), length)
    for i, c in enumerate(captions):
        ids[i, :len(c.split())] = torch.tensor([WORDS.index(w) for w in c.split()])
    return Context(ids[..., None], ids != 0)


def adapt(base, r=4, seed=0):
    """A copy of the model, frozen, with one new word row and LoRA on every attention map
    of the denoiser (self and cross) and on the cross-attention's projection of the words."""
    model, g = copy.deepcopy(base).requires_grad_(False), torch.Generator().manual_seed(seed)
    old = model.text.word
    model.text.word = nn.Embedding(len(WORDS), old.embedding_dim)
    with torch.no_grad():  # the new word starts as the mean of the colour words
        model.text.word.weight[:-1] = old.weight
        model.text.word.weight[-1] = old.weight[[VOCAB.index(c) for c in COLOURS]].mean(0)
    keep = torch.ones(len(WORDS), 1)
    keep[-1] = 0
    model.text.word.weight.register_hook(lambda grad: grad * (1 - keep))  # only "teal" learns
    for m in list(model.unet.modules()):
        names = ATTENTION if isinstance(m, MultiHeadAttention) else \
            ("proj",) if isinstance(m, CrossAttention) else ()
        for name in names:
            setattr(m, name, LoRALinear(getattr(m, name), r, alpha=2.0 * r, generator=g))
    return model



if __name__ == "__main__":
    base = trained()
    model, word = adapt(base), base.text.word.embedding_dim
    lora = sum(p.numel() for n, p in model.named_parameters() if n.endswith((".A", ".B")))
    print(f"trainable: {lora:,} adapter numbers and the new word's {word}")
    print("taught with:", teal_scenes(5, seed=21)[1][0], "| 5 images")
    g = torch.Generator().manual_seed(0)
    x, t = torch.randn(4, 3, 32, 32, generator=g), torch.rand(4, generator=g)
    old = make_scenes(4, seed=2).captions
    with torch.no_grad():
        moved = (model(x, t, context(old)) - base(x, t, captions_to_context(old))).abs().max()
    print(f"other captions, change at the start: {moved:.1e}")
