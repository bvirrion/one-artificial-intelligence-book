"""Exercise 8: the tokens whose own logit head.1.0's OV circuit does not raise most, and how
often they occur in the training text."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from copier import copier  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402

model, _ = copier()
corpus = load_corpus("base")
d, dh = model.cfg.d, model.cfg.head_d
centre = torch.eye(d) - 1 / d
unembed = model.head.weight.detach() @ torch.diag(model.norm.weight.detach()) @ centre
tokens = torch.arange(512)
att = model.blocks[1].attention
with torch.no_grad():
    read = model.blocks[1].norm1(model.token.weight[tokens] + model.position.weight.mean(0))
ov = (unembed[tokens] @ att.out.weight.detach()[:, :dh] @ att.value.weight.detach()[:dh] @ read.T).T
own = ov.argmax(1) == tokens
counts = torch.bincount(corpus.train, minlength=528)[:512].float()
share = counts / counts.sum()
print(f"tokens copied (own logit on top): {own.sum().item()} of 512")
print(f"mean frequency, copied: {share[own].mean():.5f}; not copied: {share[~own].mean():.5f}")
print(f"tokens never seen in training: {(counts == 0).sum().item()}, of them copied: "
      f"{(own & (counts == 0)).sum().item()}")
rank = (ov > ov[tokens, tokens][:, None]).sum(1)  # how many tokens beat the token itself
print(f"not copied: own token's median rank {rank[~own].float().median():.0f} "
      f"(0 = on top)")
seen = counts > 0
print(f"of the {seen.sum().item()} tokens seen in training, copied: {(own & seen).sum().item()}")
missed = tokens[seen & ~own]
names = [repr(corpus.tok.decode([int(t)])) for t in missed]
print("seen but not copied:", ", ".join(names))
