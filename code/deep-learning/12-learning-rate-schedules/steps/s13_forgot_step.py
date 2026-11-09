import torch
from lab.images import load_fashion
from lab.nets import mlp
from lab.schedules import warmup_cosine
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


def run(call_step):
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, 1570, 157, 1.0))
    used = []
    for _ in range(10):
        for batch in torch.randperm(10000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            used.append(opt.param_groups[0]["lr"])
            opt.step()
            if call_step:
                scheduler.step()
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"scheduler.step() called: {call_step!s:5}  lr used at steps 0, 1, 157, 1569: "
          f"{used[0]:.5f} {used[1]:.5f} {used[157]:.5f} {used[1569]:.5f}  test {accuracy:.3f}")


run(call_step=True)
run(call_step=False)
