import torch
from copier import copier

model, _ = copier()
d, dh = model.cfg.d, model.cfg.head_d
centre = torch.eye(d) - 1 / d
unembed = model.head.weight.detach() @ torch.diag(model.norm.weight.detach()) @ centre
tokens = torch.arange(512)  # every ordinary token
print("head      own token on top   eigenvalue score   (OV circuit, token to logit)")
for block in range(model.cfg.layers):
    norm, att = model.blocks[block].norm1, model.blocks[block].attention
    with torch.no_grad():  # each token as the attention reads it, at an average position
        read = norm(model.token.weight[tokens] + model.position.weight.mean(0))
    for j in range(model.cfg.heads):
        rows = slice(j * dh, (j + 1) * dh)
        value = att.value.weight.detach()[rows] @ read.T  # (dh, tokens)
        write = unembed[tokens] @ att.out.weight.detach()[:, rows]  # (tokens, dh)
        ov = (write @ value).T  # row i: the logits head j adds when it attends to token i
        own = (ov.argmax(1) == tokens).float().mean()
        eig = torch.linalg.eigvals(value @ write)  # the same nonzero eigenvalues as ov
        score = eig.sum().real / eig.abs().sum()
        print(f"head.{block}.{j}  {own:16.3f}   {score:16.3f}")
