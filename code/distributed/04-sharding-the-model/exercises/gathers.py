"""Exercise 7: which units ZeRO's stage 3 gathers, in the forward pass and again in the backward pass."""
import ast
import multiprocessing as mp
from pathlib import Path

import torch
import torch.nn.functional as F

STEP = Path(__file__).resolve().parents[1] / "steps" / "s05_weights_sharded.py"
tree = ast.parse(STEP.read_text(encoding="utf8"))
tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom)]
s05 = {"__name__": "s05"}
exec(compile(tree, str(STEP), "exec"), s05)
s05["tok"], s05["tokens"] = s05["load_sample"]()
s05["train_data"], _ = s05["split"](s05["tokens"])
s05["cfg"] = s05["GPTConfig"](s05["tok"].vocab_size, d=64, heads=2, layers=4, block_size=64)


def worker(rank, world, port, queue):
    group = s05["connect_mesh"](rank, world, port, timeout=10)
    model = s05["make_model"]()
    zero = s05["Zero"](model, group, 3)
    calls, phase = {"forward": [], "backward": []}, ["forward"]
    gather = zero.gather

    def counted(i):  # returns None, as a forward pre-hook must, or the hook would replace the block's input
        calls[phase[0]].append(i)
        gather(i)

    zero.gather = counted
    x, y = s05["global_batch"](s05["train_data"], torch.Generator().manual_seed(2), world, 4 // world, 64, rank)
    with zero.saving():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    phase[0] = "backward"
    loss.backward()
    zero.step()
    queue.put((rank, calls))


ctx = mp.get_context("fork")
queue = ctx.Queue()
procs = [ctx.Process(target=worker, args=(r, 2, 29570, queue)) for r in range(2)]
for p in procs:
    p.start()
calls = dict(queue.get(timeout=60) for _ in procs)[0]
for p in procs:
    p.join()
names = ["embeddings", "block 0", "block 1", "block 2", "block 3", "norm and head"]
for phase, units in calls.items():
    print(f"{phase:8}: " + ", ".join(names[i] for i in units))
