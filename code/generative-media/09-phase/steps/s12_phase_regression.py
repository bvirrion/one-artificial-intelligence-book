"""A small network that predicts each bin's phase from the log-magnitudes learns nothing."""
import numpy as np
import torch
from lab import audio, speech

torch.manual_seed(0)
utterances = speech.corpus(20, seed=4)
spec = np.concatenate([audio.stft(u.wave.astype(np.float64)) for u in utterances], axis=1).T
keep = np.abs(spec).max(axis=1) > 1e-3  # leave out silent frames
x = torch.tensor(np.log(np.abs(spec[keep]) + 1e-5), dtype=torch.float32)
phase = torch.tensor(np.angle(spec[keep]), dtype=torch.float32)
targets = {"raw angle": phase, "cos and sin": torch.cat([phase.cos(), phase.sin()], dim=1)}
print(f"{len(x)} frames of {x.shape[1]} bins")
for name, y in targets.items():
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.ReLU(),
                                torch.nn.Linear(256, y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(1500):
        batch = torch.randint(0, len(x), (256,))
        loss = ((model(x[batch]) - y[batch]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = ((model(x) - y) ** 2).mean().item()
        constant = ((y.mean(dim=0) - y) ** 2).mean().item()
    print(f"{name:>12}: squared error {final:.3f}; the best constant {constant:.3f}")
print(f"variance of an angle uniform on (-pi, pi]: pi^2 / 3 = {np.pi ** 2 / 3:.3f}")
