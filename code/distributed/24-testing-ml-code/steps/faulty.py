"""The chapter's trainer for fault tests: 30 steps of the small GPT, a checkpoint every 5 steps through lab.checkpoint,
and, if asked, a SIGKILL to itself at a given step. `from_zero` is the mutant: it loads the weights of the
checkpoint but starts again from step 0 with a fresh data generator."""
import os
import signal
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from kit import CFG, TOKENS
from lab import checkpoint, ddp, gpt


def main(path, kill_at, from_zero, steps=30):
    torch.manual_seed(0)
    model = gpt.GPT(CFG)
    state = checkpoint.TrainState(model, torch.optim.AdamW(model.parameters(), lr=3e-3),
                                  torch.Generator().manual_seed(1), 0, {"steps": steps})
    if path.exists():
        checkpoint.load(path, state)
        if from_zero:
            state.step, state.data = 0, torch.Generator().manual_seed(1)
    while state.step < steps:
        if state.step % 5 == 0:
            checkpoint.save(path, state)
        if state.step == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)
        x, y = ddp.global_batch(TOKENS, state.data, 1, 8, CFG.block_size, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        state.optimizer.zero_grad()
        loss.backward()
        state.optimizer.step()
        state.step += 1
    print(ddp.digest(model))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "from_zero")
