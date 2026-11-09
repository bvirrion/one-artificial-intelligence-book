import torch
from lab.base_model import base_model
from lab.kv import generate_cached
from lab.paged import BlockPool, Sequence, forward_paged

model, tok = base_model()
SYSTEM = tok.encode("Answer as a textbook would, and define every term you use. The question is:")
QUESTIONS = [tok.encode(" water"), tok.encode(" a cell")]
pool = BlockPool(model.cfg, blocks=16, block_tokens=16)
shared = Sequence()
forward_paged(model, torch.tensor([SYSTEM]), shared, pool)  # the system prompt, once
full = len(SYSTEM) // pool.block_tokens

seqs, rest = [], []
for q in QUESTIONS:  # each request points at the full blocks, and recomputes the partial one
    seqs.append(Sequence(shared.table[:full], full * pool.block_tokens))
    for b in shared.table[:full]:
        pool.share(b)
    rest.append(SYSTEM[full * pool.block_tokens:] + q)
shared.release(pool)

logits = [forward_paged(model, torch.tensor([r]), s, pool)[0, -1] for r, s in zip(rest, seqs, strict=True)]
outs = [[], []]
for _ in range(16):  # the two requests decode in turn, as in a batch
    for i, s in enumerate(seqs):
        outs[i].append(int(logits[i][:512].argmax()))
        logits[i] = forward_paged(model, torch.tensor([[outs[i][-1]]]), s, pool)[0, -1]

print(f"system prompt {len(SYSTEM)} tokens: {full} full blocks shared, {len(SYSTEM) % 16} tokens recomputed")
for q, s, out in zip(QUESTIONS, seqs, outs, strict=True):
    alone = generate_cached(model, torch.tensor([SYSTEM + q]), 16, temperature=0)[0, -16:].tolist()
    print(f"table {s.table}: same 16 tokens as alone: {out == alone}  {tok.decode(out)!r}")
print(f"blocks in use: {pool.in_use()}, against {sum(len(s.table) for s in seqs)} without sharing; "
      f"counts of the shared blocks: {[pool.refs[b] for b in seqs[0].table[:full]]}")
