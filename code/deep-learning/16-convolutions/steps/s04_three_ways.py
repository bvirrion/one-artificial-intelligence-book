import torch
from lab.images import load_fashion
from torch.nn import functional as F

image = load_fashion()[2][0, 0]
kernel = torch.tensor([[-1.0, 0.0, 1.0],
                       [-2.0, 0.0, 2.0],
                       [-1.0, 0.0, 1.0]])


def slide(image, kernel):
    """out[i, j] = sum of image[i + u, j + v] * kernel[u, v] over u, v, wherever it fits."""
    k = kernel.shape[0]
    rows, cols = image.shape[0] - k + 1, image.shape[1] - k + 1
    out = torch.zeros(rows, cols)
    for i in range(rows):
        for j in range(cols):
            for u in range(k):
                for v in range(k):
                    out[i, j] += image[i + u, j + v] * kernel[u, v]
    return out


out = slide(image, kernel)
print("image", tuple(image.shape), "-> feature map", tuple(out.shape))
batch = image[None, None]                   # (N, C, H, W) = (1, 1, 28, 28)
patches = F.unfold(batch, kernel_size=3)    # (1, 9, 676): one column per position
by_unfold = (kernel.flatten() @ patches[0]).reshape(26, 26)
by_conv2d = F.conv2d(batch, kernel[None, None])[0, 0]
flipped = F.conv2d(batch, kernel.flip(0, 1)[None, None])[0, 0]
print("loops against unfold   ", f"{(out - by_unfold).abs().max().item():.1e}")
print("loops against conv2d   ", f"{(out - by_conv2d).abs().max().item():.1e}")
print("conv2d, kernel flipped ", f"{(out - flipped).abs().max().item():.1e}")
