import statistics
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT

torch.manual_seed(0)
model = GPT(SMALL)  # untrained: a step's time does not depend on the values of the weights
data = load_corpus("sample").train
x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))  # T=64, B=16
spent = defaultdict(list)


def timed(name, module):
    """Hooks that add the module's forward time to spent[name]."""
    def before(mod, args):
        mod._t0 = time.perf_counter()

    def after(mod, args, out):
        spent[name].append(time.perf_counter() - mod._t0)
    module.register_forward_pre_hook(before)
    module.register_forward_hook(after)


for b, block in enumerate(model.blocks):
    timed(f"block {b} attention", block.attention)
    timed(f"block {b} feed-forward", block.feed_forward)
timed("head", model.head)
timed("whole forward", model)
with torch.no_grad():
    for _ in range(35):  # 5 warm-up calls, then 30
        F.cross_entropy(model(x).flatten(0, 1), y.flatten())
whole = statistics.median(spent.pop("whole forward")[5:])
for name, v in spent.items():
    m = statistics.median(v[5:])
    print(f"{name:22s} {m * 1e3:5.2f} ms  {m / whole:4.0%}")
print(f"{'whole forward':22s} {whole * 1e3:5.2f} ms  (no gradients)")
