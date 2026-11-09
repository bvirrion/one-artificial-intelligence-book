import torch

images = torch.zeros(64, 3, 28, 28)
print("batch        ", images.shape)
print("flatten(1)   ", images.flatten(1).shape)
print("reshape(64,-1)", images.reshape(64, -1).shape)
print("view(64,-1)  ", images.view(64, -1).shape)
print("unsqueeze(1) ", images.unsqueeze(1).shape)
print("[:, None]    ", images[:, None].shape)
print("one image    ", images[0].shape)
print("squeeze      ", images[:1].squeeze().shape)
print("squeeze(0)   ", images[:1].squeeze(0).shape)
print("permute      ", images.permute(0, 2, 3, 1).shape)
