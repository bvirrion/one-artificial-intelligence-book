import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

EXAMPLES, BLOCK, WIDTH, MOMENTUM = 12_800, 32, 32, 0.9
RATE, TARGET, CAP = 2.0, 4.8, 131_072
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def steps_to(batch, lr, seed=0, target=TARGET, examples=CAP):
    """SGD with momentum until the validation loss reaches `target`: the number of steps, or None within `examples`."""
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    g = torch.Generator().manual_seed(100 + seed)
    check = 1
    for step in range(1, examples // batch + 1):
        x, y = global_batch(train_data, g, 1, batch, BLOCK, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not loss.isfinite():
            return None
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == check:  # evaluate at steps 1, 2, 3, ... growing by 10 %: steps to target within 10 %
            if evaluate(model, val_data, BLOCK)[0] <= target:
                return step
            check = max(step + 1, round(step * 1.1))
    return None


print(f"steps to a validation loss of {TARGET}, rate {RATE}, three seeds")
for batch in (32, 64, 128, 256, 512, 1024):
    steps = [steps_to(batch, RATE, seed) for seed in (0, 1, 2)]
    mean = sum(steps) / len(steps)
    print(f"batch {batch:5d}: steps {steps}, mean {mean:6.1f}, examples {mean * batch:9,.0f}")
