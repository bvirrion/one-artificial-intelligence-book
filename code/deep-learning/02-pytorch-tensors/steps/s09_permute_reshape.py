import torch

image = torch.zeros(3, 4, 6)
image[0, :, :3] = 1.0
image[1, 2:, :] = 1.0
image[2] = 0.5
batch = image.unsqueeze(0)

right = batch.permute(0, 2, 3, 1)
wrong = batch.reshape(1, 4, 6, 3)
print("shapes", right.shape, wrong.shape)
print("same numbers overall:", right.sum().item() == wrong.sum().item())
print("same pixels:", torch.equal(right, wrong))
print("the first channel, right:")
print(right[0, :, :, 0].int())
print("the first channel, wrong:")
print(wrong[0, :, :, 0].int())
