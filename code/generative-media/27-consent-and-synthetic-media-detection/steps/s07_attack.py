"""An attacker with the detector's weights changes each fake clip by at most eps x its RMS in
every sample, to lower the detector's logit: 20 steps along the gradient's sign (Book 18's
gradient attack), then 60 steps of Adam on the change. Fakes still flagged, and the AUC."""
import torch
from detect import clips, detector, scores
from lab import audio


def sign_steps(model, fake, bound, steps=20):
    x = fake.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        (grad,) = torch.autograd.grad(model(x).sum(), x)
        x = fake + (x.detach() - bound / 8 * grad.sign() - fake).clamp(-bound, bound)
    return x.detach()


def adam_steps(model, fake, bound, steps=60):
    change = torch.zeros_like(fake, requires_grad=True)
    opt = torch.optim.Adam([change], lr=0.002)
    for _ in range(steps):
        loss = model(fake + change.clamp(-1, 1) * bound).clamp(min=-5).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (fake + change.clamp(-1, 1) * bound).detach()


if __name__ == "__main__":
    model, _ = detector("gan")
    test = clips("gan", "test")
    real, fake = test["real"], test["fake"]
    rms, plain = fake.pow(2).mean(1, keepdim=True).sqrt(), scores(model, test["real"])
    for name, attack, eps in [("sign", sign_steps, 0.3)] + [("adam", adam_steps, e)
                                                            for e in (0.01, 0.03, 0.1, 0.3)]:
        attacked = attack(model, fake, eps * rms)
        p = scores(model, attacked)
        snr = audio.snr_db(fake.numpy().ravel(), attacked.numpy().ravel())
        auc = float((plain[:, None] < p[None]).float().mean())  # AUC from pairs
        print(f"{name}  eps {eps:4.2f} x RMS (SNR {snr:5.1f} dB):"
              f"  fakes flagged {100 * float((p > 0.5).float().mean()):5.1f}%,  AUC {auc:.3f}")
