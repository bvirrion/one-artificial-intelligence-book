"""The chapter's rank: five steps of data-parallel training of the small GPT with lab.ddp, then the digest of its
weights. `stall` makes rank 3 stop answering before its second all-reduce, alive and silent, as a rank stuck in
its data loader would be. `timeout` is the socket timeout, None to wait for ever."""
import sys
import time

import torch
import torch.nn.functional as F
from kit import CFG, TOKENS
from lab import ddp, gpt


def main(rank, world, port, stall, timeout):
    group = ddp.connect(rank, world, port, timeout=timeout)
    torch.manual_seed(0)
    model = gpt.GPT(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(1)
    for step in range(5):
        x, y = ddp.global_batch(TOKENS, g, world, 4, CFG.block_size, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        if stall and rank == 3 and step == 1:
            time.sleep(3600)
        ddp.all_reduce_mean(group, model.parameters())
        opt.step()
    print(ddp.digest(model), flush=True)


if __name__ == "__main__":
    rank, world, port, stall, timeout = sys.argv[1:]
    main(int(rank), int(world), int(port), stall == "stall", None if timeout == "none" else float(timeout))
