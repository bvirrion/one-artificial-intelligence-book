import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F


class OurAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, correct=True):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        self.correct = correct
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.params, self.m, self.v, strict=True):
            m.mul_(b1).add_(p.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            if self.correct:
                m_hat, v_hat = m / (1 - b1**self.t), v / (1 - b2**self.t)
            else:
                m_hat, v_hat = m, v
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)
for correct in (True, False):
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt, early, epochs = OurAdam(model.parameters(), lr=0.01, correct=correct), [], []
    for epoch in range(3):
        total = 0.0
        for i, batch in enumerate(torch.randperm(5000).split(64)):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            for p in model.parameters():
                p.grad = None
            loss.backward()
            opt.step()
            total += loss.item()
            if epoch == 0 and i in (0, 1, 2, 5, 10, 20):
                early.append(f"{loss.item():.2f}")
        epochs.append(f"{total / 79:.3f}")
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"{'with' if correct else 'without'} bias correction, lr 0.01")
    print(f"  loss at steps 1 2 3 6 11 21: {' '.join(early)}")
    print(f"  mean loss per epoch: {' '.join(epochs)}  test accuracy {accuracy:.3f}")
