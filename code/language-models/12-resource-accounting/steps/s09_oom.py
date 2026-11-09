import resource

import torch
import torch.nn.functional as F
from lab.accounting import memory_bytes
from lab.base_model import BASE
from lab.gpt import GPT


def mapped_bytes():
    """The address space this process maps now, from /proc/self/status."""
    for line in open("/proc/self/status"):
        if line.startswith("VmSize:"):
            return int(line.split()[1]) * 1024


headroom = 2 * 2**30
limit = mapped_bytes() + headroom
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
print(f"address space limited to what the process maps now plus {headroom / 2**30:.0f} GiB")
torch.manual_seed(0)
model = GPT(BASE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for B in (8, 64, 512):
    print(f"B={B:3d}: predicted {memory_bytes(BASE, B, 128)['total'] / 2**30:6.2f} GiB", flush=True)
    x = torch.randint(BASE.vocab_size, (B, 128))
    try:
        loss = F.cross_entropy(model(x).flatten(0, 1), x.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    except RuntimeError as error:
        message = str(error).split("err == 0. ")[-1].replace(". Error", ".\n       Error")
        print(f"       RuntimeError: {message}")
        break
    print(f"       trained one step, loss {loss.item():.3f}")
