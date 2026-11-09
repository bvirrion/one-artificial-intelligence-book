from lab.images import load_digits
from lab.nets import mlp

train_x, train_y, test_x, test_y = load_digits()
print("batch shape:", train_x[:32].shape)
model = mlp((64, 128, 10))
print(model(train_x[:32].flatten(1)).shape)
print(model(train_x[:32]).shape)
