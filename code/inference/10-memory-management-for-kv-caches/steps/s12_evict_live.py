import torch
from lab.base_model import base_model
from lab.kv import generate_cached
from lab.paged import BlockPool, Sequence, forward_paged


class EagerPool(BlockPool):
    def allocate(self):
        if not self.free and self.block_of:  # the bug: the oldest registered block, whether referenced or not
            h, b = next(iter(self.block_of.items()))
            del self.block_of[h], self.hash_of[b]
            self.cached.pop(h, None)
            self.refs[b] = 0
            self.free.append(b)
        return super().allocate()


model, tok = base_model()
prompts = [tok.encode("Answer as a textbook would, and define every term you use. The question is: water"),
           tok.encode("The cell is the smallest")]
pool, seqs = EagerPool(model.cfg, blocks=4, block_tokens=16), [Sequence(), Sequence()]
logits = [forward_paged(model, torch.tensor([p]), s, pool)[0, -1] for p, s in zip(prompts, seqs, strict=True)]
pool.register(seqs[0], ["system:0", "system:1"])  # the system prompt's full blocks, for later requests
outs = [[], []]
for _ in range(16):
    for i, s in enumerate(seqs):
        outs[i].append(int(logits[i][:512].argmax()))
        logits[i] = forward_paged(model, torch.tensor([[outs[i][-1]]]), s, pool)[0, -1]
for p, s, out in zip(prompts, seqs, outs, strict=True):
    alone = generate_cached(model, torch.tensor([p]), 16, temperature=0)[0, -16:].tolist()
    print(f"table {s.table}: same 16 tokens as alone: {out == alone}  {tok.decode(out)!r}")
