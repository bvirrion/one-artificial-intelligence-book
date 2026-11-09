import sys
import torch
from common import GPT, SCRATCH, pretrain
which = sys.argv[1]
if which == "small":
    m = GPT(64, 2, 2, 64)
    pretrain(m, 3000, 16, 64, log=1000)
else:
    m = GPT(128, 4, 4, 128)
    print(sum(p.numel() for p in m.parameters()))
    pretrain(m, 3000, 8, 128, log=500)
torch.save(m.state_dict(), f"{SCRATCH}/{which}.pt")
