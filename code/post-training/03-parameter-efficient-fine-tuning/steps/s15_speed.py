import time

import torch
from lab.base_model import base_model
from lab.chat import SPECIALS
from lab.lora import add_lora, merge_lora, unmerge_lora
from lab.sft import IGNORE, collate, example
from lab.tasks import make_tasks


def per_call(fn, repeats=40):
    """Median wall time of fn() in milliseconds, after five calls to warm up."""
    for _ in range(5):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1000 * sorted(times)[repeats // 2]


torch.set_num_threads(1)
print("model  trained  forward ms  training step ms  optimizer state (numbers)  merge and "
      "unmerge ms")
for size in ("small", "base"):
    for mode in ("full", "lora"):
        model, tok = base_model(size)
        if mode == "lora":
            add_lora(model, r=4, alpha=8.0)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3,
                                weight_decay=0.0)
        x, y = collate([example(tok, t) for t in make_tasks(16, seed=1)], SPECIALS["pad"])

        def forward(model=model, x=x):
            with torch.no_grad():
                model(x)

        def train_step(model=model, opt=opt, x=x, y=y):
            loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                     ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            opt.step()

        def swap(model=model):
            merge_lora(model)
            unmerge_lora(model)

        fwd, step = per_call(forward), per_call(train_step)
        state = sum(v.numel() for s in opt.state.values() for v in s.values() if v.dim() > 0)
        merge = f"{per_call(swap):.3f}" if mode == "lora" else "-"
        print(f"{size:<6} {mode:<7} {fwd:>10.2f} {step:>17.2f}  {state:>25,}  {merge:>20}")
