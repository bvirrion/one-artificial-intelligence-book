"""An image as a sequence: one 32 x 32 scene cut into 4 x 4 patches, 64 tokens of 48 numbers
each, in row-major order; and the patches put back together."""
import torch
from lab import scenes
from lab.denoisers import patchify, unpatchify

if __name__ == "__main__":
    s = scenes.make_scenes(1, 20_100, objects=(1, 1))
    image = s.images
    tokens = patchify(image, 4)
    print(f"'{s.captions[0]}': image {tuple(image.shape)} -> tokens {tuple(tokens.shape)}")
    back = unpatchify(tokens, 4, 3, (32, 32))
    print(f"round trip exact: {torch.equal(back, image)}")
    busy = (tokens.std(-1) > 0.01).nonzero()[:, 1].tolist()
    print(f"patches that hold part of the object: {len(busy)} of 64, numbers {busy}")
    r, c = divmod(busy[0], 8)
    print(f"patch {busy[0]} is row {r}, column {c}: pixels {4 * r}-{4 * r + 3},"
          f" {4 * c}-{4 * c + 3}")
