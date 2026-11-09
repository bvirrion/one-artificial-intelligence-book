import torch
from s06_sweep import probe
from s09_denoise import autoencoder, data, mask, mse, train
from torch import nn

train_x, train_y, test_x, test_y = data()
noisy = mask(test_x, torch.Generator().manual_seed(1))
print("       error against the clean image          probe on the code    plain on")
print("seed   plain   denoising   do nothing         plain   denoising    clean images")
for seed in (0, 1, 2):
    plain = train(autoencoder(32, seed=seed), train_x, seed=seed)
    denoising = train(autoencoder(32, seed=seed), train_x, seed=seed, corrupt=mask)
    errors = [mse(m, noisy, target=test_x) for m in (plain, denoising, nn.Identity())]
    scores = [probe(m[0], train_x, train_y, test_x, test_y) for m in (plain, denoising)]
    print(f"  {seed}   {errors[0]:.4f}  {errors[1]:9.4f}  {errors[2]:11.4f}"
          f"   {scores[0]:13.3f}  {scores[1]:10.3f}   {mse(plain, test_x):13.4f}")
