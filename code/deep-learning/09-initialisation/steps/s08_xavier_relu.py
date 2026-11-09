import torch
from lab.nets import init_kaiming, init_xavier, mlp


def second_moments(init):
    torch.manual_seed(0)
    x = torch.randn(4096, 256)
    model = init(mlp((256, *[256] * 21)))
    before, after = [], []
    for number, layer in enumerate(model):
        if number % 2 == 0:
            layer.register_forward_hook(lambda _m, _i, o: before.append(o.var().item()))
        else:
            layer.register_forward_hook(lambda _m, _i, o: after.append(o.pow(2).mean().item()))
    with torch.no_grad():
        model(x)
    return before, after


z = torch.randn(1_000_000, generator=torch.Generator().manual_seed(0))
print(f"for a zero-mean Gaussian y: E[relu(y)^2] / Var(y) = {z.relu().pow(2).mean() / z.var():.3f}")
for name, init in (("Xavier", init_xavier), ("Kaiming", init_kaiming)):
    before, after = second_moments(init)
    print(name)
    for number in (1, 2, 5, 10, 20):
        print(f"  layer {number:2d}  Var(y) {before[number - 1]:.3e}  E[relu(y)^2] {after[number - 1]:.3e}")
