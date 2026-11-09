import torch
from s01_autoencoder import autoencoder, data, mse, train
from s04_pca import linear_autoencoder, pca

train_x, _, test_x, _ = data()
small = train(autoencoder(32), train_x)
wide = train(linear_autoencoder(784), train_x)  # a code as wide as the image
noise = torch.rand(1_000, 784, generator=torch.Generator().manual_seed(1))  # no clothing
print("                      test images   noise images")
for name, model in (("code of 32", small), ("code of 784, linear", wide)):
    print(f"{name:20s}  {mse(model, test_x):11.5f}   {mse(model, noise):12.5f}")
_, _, vt = pca(train_x)
with torch.no_grad():
    product = wide[1].weight @ wide[0].weight  # the 784 x 784 map the two layers make
    gap = ((product - torch.eye(784)) @ vt.T).norm(dim=0)  # distance along each direction
print(f"distance from the identity, first 32 principal directions: {gap[:32].mean():.3f}")
print(f"distance from the identity, last 384 principal directions: {gap[-384:].mean():.3f}")
