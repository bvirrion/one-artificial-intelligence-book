"""Patch embedding two ways: a linear map of each flattened patch, and a convolution whose
kernel and stride are the patch size, given the same weights. The two agree."""
import torch
from lab import scenes, vit

if __name__ == "__main__":
    torch.manual_seed(0)
    model = vit.ViT(vit.ViTConfig(d=32, heads=2, layers=2))
    images = scenes.make_scenes(8, 20_101).images
    linear = model.tokens(images)
    conv = torch.nn.Conv2d(3, 32, kernel_size=4, stride=4)
    with torch.no_grad():
        conv.weight.copy_(model.embed.weight.view(32, 3, 4, 4))
        conv.bias.copy_(model.embed.bias)
        strided = conv(images).flatten(2).transpose(1, 2)
    print(f"linear on patches {tuple(linear.shape)}, strided convolution"
          f" {tuple(strided.shape)}")
    print(f"largest difference {(linear - strided).abs().max():.1e}")
    print(f"parameters: {model.embed.weight.numel() + model.embed.bias.numel():,}"
          f" = 48 x 32 + 32")
