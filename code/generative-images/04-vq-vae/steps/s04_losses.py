import torch
from lab.toy2d import sample
from s01_quantise import quantise
from s02_no_grad import TinyVQ, grad_norm
from s03_straight_through import straight_through


def vq_terms(z, codebook):
    """The codebook term pulls codes to the encoder; the commitment term pulls it back."""
    q, idx = quantise(z, codebook)
    codebook_loss = ((z.detach() - q) ** 2).sum(-1).mean()
    commitment = ((z - q.detach()) ** 2).sum(-1).mean()
    return straight_through(z, q), idx, codebook_loss, commitment


def which_parts(model, x, beta=0.25):
    """Backpropagate each term alone and print which parts of the model it reaches."""
    z = model.enc(x)
    st, _, codebook_loss, commitment = vq_terms(z, model.codebook)
    terms = {"reconstruction": ((model.dec(st) - x) ** 2).sum(1).mean(),
             "codebook": codebook_loss, "commitment": beta * commitment}
    for name, term in terms.items():
        model.zero_grad(set_to_none=True)
        term.backward(retain_graph=True)
        print(f"{name:15s} encoder {grad_norm(model.enc):>7s}  codebook"
              f" {grad_norm(model.codebook):>7s}  decoder {grad_norm(model.dec):>7s}")


def train_vq(model, x, steps=500, beta=0.25, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        st, _, codebook_loss, commitment = vq_terms(model.enc(x), model.codebook)
        loss = ((model.dec(st) - x) ** 2).sum(1).mean() + codebook_loss + beta * commitment
        opt.zero_grad()
        loss.backward()
        opt.step()
    st, idx, *_ = vq_terms(model.enc(x), model.codebook)
    rec = ((model.dec(st) - x) ** 2).sum(1).mean()
    print(f"beta {beta}: reconstruction {rec.item():.3f}, codes used {len(idx.unique())} of 8")
    return model


if __name__ == "__main__":
    x = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()
    which_parts(TinyVQ(), x)
    for beta in (0.25, 2.0, 20.0):
        train_vq(TinyVQ(), x, beta=beta)
