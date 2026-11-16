import sys
from pathlib import Path

import torch
from lab.denoisers import Context, UNet
from lab.scenes import VOCAB, encode_captions
from lab.vit import EncoderBlock
from torch import nn

CH18 = Path(__file__).resolve().parents[2] / "18-project-from-points-to-small-images"
sys.path.append(str(CH18 / "steps"))  # chapter 18's loop and schedule
LENGTH, WIDTH = 12, 64  # words per caption at most; width of a word's vector


class TextEncoder(nn.Module):
    """Caption word ids -> one vector per word: embeddings, learned positions, two blocks."""

    def __init__(self, d=WIDTH, layers=2, heads=4):
        super().__init__()
        self.word = nn.Embedding(len(VOCAB), d)
        self.position = nn.Parameter(0.02 * torch.randn(1, LENGTH, d))
        self.blocks = nn.Sequential(*[EncoderBlock(d, heads) for _ in range(layers)])

    def forward(self, ids):
        return self.blocks(self.word(ids) + self.position[:, :ids.shape[1]])


class TextToImage(nn.Module):
    """A U-Net that reads a caption by cross-attention; the caption arrives as a Context whose
    tokens hold the word ids, so that lab.diffusion can drop it like any condition."""

    def __init__(self):
        super().__init__()
        self.text = TextEncoder()
        self.unet = UNet(3, base=16, mults=(1, 2, 2), attention=(False, False, True),
                         context_dim=WIDTH)  # cross-attention at 8 x 8 and in the middle

    def null_cond(self, n):
        return Context(torch.zeros(n, 1, 1), torch.zeros(n, 1, dtype=torch.bool))

    def forward(self, x, t, cond):
        words = self.text(cond.tokens[..., 0].long())
        return self.unet(x, t, Context(words, cond.mask))


def captions_to_context(captions):
    ids, mask = encode_captions(captions, LENGTH)
    return Context(ids.float()[..., None], mask)


if __name__ == "__main__":
    model = TextToImage()
    cond = captions_to_context(["a small red disc at the top left",
                                "a large blue square left of a small yellow cross"])
    print(f"text encoder {sum(p.numel() for p in model.text.parameters()):,} parameters,"
          f" U-Net {sum(p.numel() for p in model.unet.parameters()):,}")
    print("word ids:", cond.tokens[1, :, 0].long().tolist())
    print("output:", tuple(model(torch.zeros(2, 3, 32, 32), torch.rand(2), cond).shape))
