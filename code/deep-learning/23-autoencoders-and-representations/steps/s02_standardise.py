from s01_autoencoder import autoencoder, data, mse, train

train_x, _, test_x, _ = data()
mean, std = train_x.mean(), train_x.std()
train_z, test_z = (train_x - mean) / std, (test_x - mean) / std  # standardised inputs
print(f"pixels standardised with mean {mean:.3f} and spread {std:.3f}")
below, above = (test_z < 0).float().mean(), (test_z > 1).float().mean()
print(f"test values below 0: {below:.1%}, above 1: {above:.1%}")
model = train(autoencoder(32), train_z)
print(f"reconstruction error, standardised units: {mse(model, test_z):.4f}")
best = ((test_z.clamp(0, 1) - test_z) ** 2).mean()  # each value to the nearest of [0, 1]
print(f"the best that any output in [0, 1] can do: {best:.4f}")
