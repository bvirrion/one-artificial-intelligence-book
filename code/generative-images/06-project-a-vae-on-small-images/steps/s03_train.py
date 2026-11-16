import torch
from lab.genzoo import fashion_vae
from lab.vae import gaussian_kl
from s01_acceptance import data


def rate_distortion(model, x, batch=500):
    """Test-set averages, in nats per image: KL(q(z|x) || p(z)), and -log p(x|z) at z ~ q."""
    g, rate, dist = torch.Generator().manual_seed(1), 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out, mean, logvar, z = model(x[i:i + batch], g)
            rate += float(gaussian_kl(mean, logvar).sum())
            dist += float(model.nll(x[i:i + batch], out).sum())
    return rate / len(x), dist / len(x)


if __name__ == "__main__":
    model = fashion_vae(beta=1.0)  # trained once (about four minutes), then loaded
    log = model.report
    print("step  rate  distortion   (training batches, nats per image)")
    for step, kl, rec in zip(log["step"], log["kl"], log["rec"], strict=True):
        if step % 300 == 0:
            print(f"{step:4d} {kl:5.1f} {rec:11.1f}")
    _, test, _ = data()
    rate, dist = rate_distortion(model, test)
    with torch.no_grad():
        error = float(((model.reconstruct(test) - test) ** 2).mean())
    print(f"test: rate {rate:.1f}, distortion {dist:.1f}, ELBO {-(rate + dist):.1f} nats;"
          f" rebuild error {error:.4f}")
