import torch

torch.manual_seed(0)
signal = 5.0 + torch.randn(30)
for beta in (0.9, 0.99):
    m = 0.0
    print(f"beta {beta}: the average of a signal near 5, starting from 0")
    for t, g in enumerate(signal.tolist(), start=1):
        m = beta * m + (1 - beta) * g
        if t in (1, 2, 5, 10, 30):
            print(f"  step {t:2d}  average {m:6.3f}  corrected m / (1 - beta^t) {m / (1 - beta**t):6.3f}")
