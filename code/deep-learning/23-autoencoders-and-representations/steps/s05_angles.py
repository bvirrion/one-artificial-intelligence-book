import torch
from s01_autoencoder import data, train
from s04_pca import linear_autoencoder, pca

train_x, _, _, _ = data()
_, _, vt = pca(train_x)
k = 32
model = train(linear_autoencoder(k), train_x, epochs=20)
decoder = model[1].weight.detach()  # 784 x k: one image per code number, added up
basis, _ = torch.linalg.qr(decoder)  # an orthonormal basis of the same subspace
cosines = torch.linalg.svdvals(vt[:k] @ basis)  # cosines of the principal angles
print(f"principal angles, cosines: largest {cosines.max():.3f},"
      f" median {cosines.median():.3f}, smallest {cosines.min():.3f}")
print(f"cosines above 0.99: {(cosines > 0.99).sum()} of {k}")
columns = decoder / decoder.norm(dim=0)
match = (vt[:k] @ columns).abs().max(0).values  # each column against its closest direction
print(f"each decoder column against its closest principal direction:"
      f" median {match.median():.3f}, largest {match.max():.3f}")
