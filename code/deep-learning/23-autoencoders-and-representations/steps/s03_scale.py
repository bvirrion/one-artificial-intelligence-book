from s01_autoencoder import autoencoder, data, mse, train
from torch import nn

train_x, _, test_x, _ = data()
mean, std = train_x.mean(), train_x.std()
train_z, test_z = (train_x - mean) / std, (test_x - mean) / std
linear_out = autoencoder(32)
linear_out[1][-1] = nn.Identity()  # no sigmoid: the decoder may write any value
train(linear_out, train_z)
plain = train(autoencoder(32), train_x)
print(f"pixels in [0, 1], sigmoid output: {mse(plain, test_x):.4f}")
print(f"standardised, linear output     : {mse(linear_out, test_z):.4f}")
print(f"the same, in pixel units        : {mse(linear_out, test_z) * std**2:.4f}")
