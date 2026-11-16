"""Exercise 7: calibrate on what will be met. A new head, the same shape as s09's, trained on
the 50 calibration families at depths 30, 100, 300 and 1,000 instead of 1,000 alone; then
s10's table for both heads."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import fold  # noqa: E402
import protein  # noqa: E402
import structure  # noqa: E402
import torch  # noqa: E402

DEPTHS = (1000, 300, 100, 30)
model = fold.trained()


def examples(seeds):
    out = {d: [] for d in DEPTHS}
    for seed in seeds:
        fam = protein.Family(seed)
        msa = fam.sample(1000, 0)
        for depth in DEPTHS:
            residue, pair = fold.features(msa[:depth])
            pred = structure.predict(model, residue, pair)
            out[depth].append((pred["h"], pred["spread"],
                               torch.tensor(100 * protein.lddt(pred["pos"], fam.pos),
                                            dtype=torch.float32)))
    return out


calib, test = examples(range(1000, 1050)), examples(range(2000, 2050))
h, spread, target = (torch.stack([e[k] for d in DEPTHS for e in calib[d]]) for k in range(3))
torch.manual_seed(0)
new = structure.Head()
opt = torch.optim.Adam(new.parameters(), lr=1e-3)
for _ in range(2000):
    loss = ((new(h, spread) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
for name, head in (("calibrated at 1,000", structure.head()), ("calibrated at all four", new)):
    for depth in DEPTHS:
        with torch.no_grad():
            said = torch.cat([head(e[0], e[1]) for e in test[depth]]).numpy()
        got = torch.cat([e[2] for e in test[depth]]).numpy()
        wrong = ((said > 70) & (got < 50)).mean()
        print(f"{name}, depth {depth:5,}: mean pLDDT {said.mean():5.1f}, mean lDDT "
              f"{got.mean():5.1f}; confident and wrong {wrong:.1%}")
