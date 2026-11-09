import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import checkpoint
from lab.base_model import domain_losses, full_loss
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import RunConfig, param_groups
from lab.runcache import cache_dir
from lab.runlog import EvalHook
from lab.runplan import plan, save_plan


def seconds(work, repeat=1):
    start = time.perf_counter()
    for _ in range(repeat):
        work()
    return (time.perf_counter() - start) / repeat


cfg = RunConfig(steps=6000)  # G3 and the book's recipe, three times as long as ch. 17's run
launch = seconds(lambda: subprocess.run([sys.executable, "-c", "import lab.run"], check=True))
start = time.perf_counter()
corpus = load_corpus(cfg.corpus)
load = time.perf_counter() - start
torch.manual_seed(cfg.seed)
model = GPT(GPTConfig(corpus.tok.vocab_size, cfg.d, cfg.heads, cfg.blocks, cfg.block_size))
opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.peak)
g = torch.Generator().manual_seed(cfg.seed)
for i in range(110):  # ten updates to warm up, then a hundred timed
    if i == 10:
        start = time.perf_counter()
    x, y = batch(corpus.train, cfg.block_size, cfg.batch, g)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
rate = 100 * cfg.batch * cfg.block_size / (time.perf_counter() - start)
tokens = cfg.steps * cfg.batch * cfg.block_size
hook = EvalHook(corpus.val, cfg.eval_windows, cfg.eval_every, block_size=cfg.block_size)
evaluation = seconds(lambda: hook(cfg.eval_every - 1, model), 10) / cfg.eval_every  # per update
state = checkpoint.TrainState(model, opt, g, 0, {})
with tempfile.TemporaryDirectory() as tmp:
    save = seconds(lambda: checkpoint.save(Path(tmp) / "checkpoint.pt", state), 10)
final = seconds(lambda: (full_loss(model, corpus.val), domain_losses(model, corpus)))
sheet = plan(cfg, tokens, rate, ckpt_seconds=save, eval_fraction=evaluation * rate / (cfg.batch * cfg.block_size),
             fixed={"launch": launch, "tokenising": load, "final scoring": final})
print(f"run         G3, {sheet.updates:,} updates of {cfg.batch} windows of {cfg.block_size} tokens: {tokens:,} tokens")
print(f"parameters  {sheet.parameters:,}; rate {rate:,.0f} tokens a second, measured on 100 updates")
print("memory      " + ", ".join(f"{k} {v / 1e6:.2f} MB" for k, v in sheet.memory.items()))
print(f"disk        {sheet.checkpoint_bytes / 1e6:.2f} MB a checkpoint: parameters and two moments")
print(sheet.table())
OUT = cache_dir() / "pretraining-24"
if not (OUT / "plan.json").exists():  # the plan made before the run is the one s04 scores; a rerun keeps it
    OUT.mkdir(parents=True, exist_ok=True)
    save_plan(sheet, OUT / "plan.json")
