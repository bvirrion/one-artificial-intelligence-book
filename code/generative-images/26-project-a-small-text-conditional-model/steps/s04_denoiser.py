import sys
from pathlib import Path

import torch
from lab.denoisers import UNet

CH21 = Path(__file__).resolve().parents[2] / "21-text-conditioning-and-guidance"
sys.path.insert(0, str(CH21 / "steps"))
from s02_text_model import WIDTH, TextToImage, captions_to_context  # noqa: E402


class LatentTextToImage(TextToImage):
    """Chapter 21's text encoder and cross-attention, on 4 x 8 x 8 latents: a U-Net of two
    levels (8 x 8 and 4 x 4), attention and cross-attention at both and in the middle."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.unet = UNet(4, base=32, mults=(1, 2), attention=(True, True), context_dim=WIDTH)


if __name__ == "__main__":
    model = LatentTextToImage()
    cond = captions_to_context(["a small red disc at the top left",
                                "a large blue square left of a small yellow cross"])
    print(f"text encoder {sum(p.numel() for p in model.text.parameters()):,} parameters,"
          f" latent U-Net {sum(p.numel() for p in model.unet.parameters()):,}")
    print("output:", tuple(model(torch.zeros(2, 4, 8, 8), torch.rand(2), cond).shape))
