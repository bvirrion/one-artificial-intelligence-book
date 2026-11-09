"""Weekend problem: the collapse detector along every Siamese run of the chapter, every 10 steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s02_simsiam import networks, trained  # noqa: E402
from s08_mae import textures  # noqa: E402
from torch.nn import functional as F  # noqa: E402

RUNS = {"SimSiam": {}, "SimSiam, 2,000 steps": {"steps": 2_000},
        "no stop-gradient": {"stop": False}, "no stop, BN output": {"stop": False, "output_bn": True},
        "no predictor": {"predictor": False},
        **{f"BYOL, tau {t}": {"trainer": "s05_momentum:byol", "tau": t} for t in (0.0, 0.9, 0.99, 0.999, 1.0)},
        "VICReg": {"trainer": "s07_vicreg:vicreg"}}
THRESHOLD, WARM_UP = 0.02, 100

if __name__ == "__main__":
    print(f"threshold {THRESHOLD}, alarms counted from step {WARM_UP}")
    print("run                      step 0   step 100   peak    last    first alarm   alarms   probe")
    for name, changes in RUNS.items():
        _, record = trained(**changes)
        spreads = dict(record["spreads"])
        late = {s: v for s, v in spreads.items() if s >= WARM_UP}
        alarms = [s for s, v in sorted(late.items()) if v < THRESHOLD]
        first = str(alarms[0]) if alarms else "-"
        print(f"{name:22s}   {spreads[0]:.4f}   {spreads[100]:.4f}   {max(spreads.values()):.4f}  "
              f"{record['spreads'][-1][1]:.4f}   {first:>11s}   {len(alarms):3d}/{len(late)}   "
              f"{record['probes'][-1][1]:.3f}")
    for name in ("no stop, BN output", "BYOL, tau 0.999"):
        _, record = trained(**RUNS[name])
        low = [s for s, v in record["spreads"] if s >= WARM_UP and v < THRESHOLD]
        near = next((s for s, v in enumerate(record["losses"], 1) if v < -0.99), None)
        print(f"{name}: alarms at steps {low}; loss first below -0.99 after {near} steps")
    for name in ("SimSiam", "no stop-gradient", "no stop, BN output"):
        losses = trained(**RUNS[name])[1]["losses"]
        means = ", ".join(f"{sum(losses[s - 25:s]) / 25:.3f}" for s in (100, 200, 500, 1000))
        print(f"{name}: loss over the 25 steps before steps 100, 200, 500, 1000: {means}")
    state, _ = trained(**RUNS["no stop, BN output"])
    gamma, beta = state["projector"]["4.weight"], state["projector"]["4.bias"]
    print(f"its output batch norm after training: |beta| {beta.norm():.2f}, |gamma| {gamma.norm():.2f} "
          f"(at the start 0 and {64 ** 0.5:.0f})")
    f, g, _ = networks(**RUNS["no stop, BN output"])
    with torch.no_grad():
        z = g(f(textures(500, seed=5)[0]))
    u = F.normalize(z, dim=1)
    near = (u @ F.normalize(u.mean(0), dim=0) > 0.999).float().mean()
    far = (z - z.mean(0)).norm(dim=1)
    print(f"its 500 outputs: {near:.1%} within cosine 0.999 of their mean direction; distance from "
          f"the mean: median {far.median():.1f}, largest {far.max():.1f}")
