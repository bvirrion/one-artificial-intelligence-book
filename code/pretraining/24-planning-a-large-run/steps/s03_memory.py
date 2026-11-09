import re
import resource
from dataclasses import replace

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import RunConfig, param_groups
from lab.runplan import plan


def heap():
    """Bytes of this process's data segment: what the cap below counts."""
    return int(re.search(r"VmData:\s+(\d+)", open("/proc/self/status").read()).group(1)) * 1024


def two_updates(cfg, corpus, cap):
    """Build cfg's model under a cap of `cap` bytes above the heap as it is now; report how far two updates get."""
    resource.setrlimit(resource.RLIMIT_DATA, (heap() + cap, resource.RLIM_INFINITY))
    done = "nothing"
    try:
        torch.manual_seed(cfg.seed)
        model = GPT(GPTConfig(corpus.tok.vocab_size, cfg.d, cfg.heads, cfg.blocks, cfg.block_size))
        opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.peak)
        g = torch.Generator().manual_seed(cfg.seed)
        for update in (1, 2):
            x, y = batch(corpus.train, cfg.block_size, cfg.batch, g)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            done = f"update {update}'s backward pass"
            opt.step()
            done = f"update {update}"
        return "both updates"
    except RuntimeError as error:
        return f"{done}, then the allocator: {str(error).split(': ')[1]}"  # the message without its byte count
    finally:
        resource.setrlimit(resource.RLIMIT_DATA, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))


corpus = load_corpus("base")
cfg = replace(RunConfig(), d=768, heads=12, blocks=8, batch=2)  # 57.5 million parameters, few activations
for optimiser in (None, "adamw"):
    sheet = plan(cfg, cfg.steps * cfg.batch * cfg.block_size, 1.0, optimiser=optimiser)
    cap = int(1.25 * sheet.memory["total"])  # the plan's bytes and a quarter more
    print(f"optimiser {optimiser}: planned {sheet.memory['total'] / 1e6:.1f} MB, cap {cap / 1e6:.1f} MB")
    print(f"  {two_updates(cfg, corpus, cap)}")
