import torch

x = torch.ones(3)
print("start", x._version)
x.add_(1)
print("after add_", x._version)
x[0] = 5
print("after x[0] = 5", x._version)
v = x[1:]
v.mul_(2)
print("after writing through a view", x._version, " view", v._version)
y = x + 1
print("x + 1 leaves it", x._version, " y", y._version)
