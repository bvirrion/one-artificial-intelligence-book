"""A front end that keeps one frame in 8: some targets no longer fit. Their CTC loss is
infinite; one step on it fills the model with nan, and zero_infinity hides them instead."""
import torch
import torch.nn.functional as F
from lab import asr, speech

torch.manual_seed(0)
train = speech.corpus(2000, seed=0)
feats = [asr.features(u.wave) for u in train]
targets = [asr.encode(u.text) for u in train]
model = asr.CTCModel(stride=8)
out = model.out_lengths(torch.tensor([f.shape[1] for f in feats]))
need = torch.tensor([len(t) + sum(a == b for a, b in zip(t[:-1], t[1:], strict=True))
                     for t in targets])
short = [i for i in range(len(train)) if out[i] < need[i]]
print(f"one frame in 8: {len(short)} of {len(train)} utterances too short,"
      f" speakers {sorted({train[i].speaker for i in short})}")
batch = short[:1] + list(range(15))
x, lengths = asr.pad([feats[i] for i in batch])
y = torch.cat([torch.tensor(targets[i]) for i in batch])
y_len = torch.tensor([len(targets[i]) for i in batch])
for zero in (False, True):
    m = asr.CTCModel(stride=8)
    m.load_state_dict(model.state_dict())
    lp, n = m(x, lengths)
    each = F.ctc_loss(lp.transpose(0, 1), y, n, y_len, reduction="none", zero_infinity=zero)
    loss = each.mean()
    loss.backward()
    grads = sum(int(torch.isnan(p.grad).sum()) for p in m.parameters())
    first = each[:3].detach().numpy().round(1)
    print(f"zero_infinity={zero}: losses {first}..., mean {float(loss.detach()):.2f};"
          f" nan gradients {grads:,}")
