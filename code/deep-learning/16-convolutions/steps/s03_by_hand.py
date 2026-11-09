import torch
from lab.images import load_fashion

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
print("image, rows 11-15, columns 22-27")
for row in image[11:16, 22:28]:
    print(" ".join(f"{v:5.2f}" for v in row))
print("feature map, rows 11-13, columns 22-25: centred on image rows 12-14, columns 23-26")
for row in out[11:14, 22:26]:
    print(" ".join(f"{v:5.2f}" for v in row))
