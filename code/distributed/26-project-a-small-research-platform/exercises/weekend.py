"""Weekend problem: what the platform costs a run on this laptop, measured, and the rate of silent errors above
which it pays for itself. Timings change from run to run; the solution quotes them rounded."""
import statistics
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from lab import ddp, researchkit, tracker
from lab.model import TinyGPT
from lab.runcache import ROOT
from lab.trainer import evaluate, split


def bare():
    """The same training as train_rank, in this process, with no queue, record, checkpoint or second process."""
    c = researchkit.RunConfig()
    train_data, val_data = split(researchkit.tokens(ROOT / c.data))
    torch.manual_seed(c.seed)
    model = TinyGPT(512, d=c.d, block_size=c.block)
    opt, gen = torch.optim.Adam(model.parameters(), lr=c.lr), torch.Generator().manual_seed(c.seed + 1)
    for _ in range(c.steps):
        x, y = ddp.global_batch(train_data, gen, 1, c.batch, c.block, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return ddp.digest(model), evaluate(model, val_data, c.block)[0]


def timed(f):
    start = time.perf_counter()
    out = f()
    return time.perf_counter() - start, out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        digest, _ = bare()  # also warms the token cache
        b = statistics.median(timed(bare)[0] for _ in range(3))
        runs = [timed(lambda: researchkit.launch(None, tmp)) for _ in range(3)]
        p = statistics.median(t for t, _ in runs)
        same = tracker.load_run(tmp, runs[0][1])["result"]["digest"] == digest
        start = [sys.executable, "-c", "import torch, lab.researchkit"]
        proc = statistics.median(timed(lambda: subprocess.run(start, check=True, cwd=ROOT))[0] for _ in range(3))
    fixed = p - b
    print(f"the bare loop ends with the platform's weights: {same}")
    print(f"a 60-step run: {b:.2f} s in a bare loop, {p:.2f} s through the platform; fixed cost {fixed:.2f} s a run")
    print(f"of which two new processes, supervisor and rank, at {proc:.2f} s each to start and import")
    print("break-even rate of silent errors p* = o / R per setting, in runs; R: the cost of one error believed")
    for length, seconds in (("this laptop's run", b), ("a one-hour run", 3600), ("a one-day run", 86400)):
        # o: what measuring one setting costs beyond one bare run, in bare runs, for k seeds: k (1 + f / T) - 1
        for rule, k in (("fixed cost", 1), ("and three seeds", 3)):
            o = k * (1 + fixed / seconds) - 1
            cells = ", ".join(f"R={R}: {o / R:.2g}" for R in (10, 100, 1000))
            print(f"  {length:17s} {rule:15s} o = {o:7.2g} runs; p* {cells}")
