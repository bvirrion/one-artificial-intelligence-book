import torch
from lab.images import load_digits
from s10_digits import descend, train_digits

if __name__ == "__main__":
    E, _ = train_digits()
    x_test, g = load_digits()[2], torch.Generator().manual_seed(3)
    with torch.no_grad():
        clean = E(x_test)
        print(f"clean test digits: mean energy {clean.mean():.3f}")
        for sigma in (0.05, 0.1, 0.2, 0.4):
            noisy = (x_test + sigma * torch.randn(x_test.shape, generator=g)).clamp(0, 1)
            e = E(noisy)
            lower = (clean[:, None] < e[None, :]).float().mean()
            print(f"noise sd {sigma:4.2f}: mean energy {e.mean():.3f};"
                  f" P(clean below noisy) {lower:.3f}")
    noisy = (x_test + 0.2 * torch.randn(x_test.shape, generator=g)).clamp(0, 1)
    for k in (0, 5, 20, 50):
        back = descend(E, noisy, k=k, noise=0.0) if k else noisy
        err = (back - x_test).abs().mean()
        print(f"{k:2d} descent steps on noisy digits (sd 0.2): mean pixel error {err:.4f}")
