"""The weekend logbook: a healthy run whose target loses its mask at move 6000, and three changes tried on it."""
from common import STEPS

SOURCE = (STEPS / "s14_no_mask.py").read_text(encoding="utf8").split('print("no terminal mask')[0]
SOURCE = SOURCE.replace("target_net=True, watch=None, period=500):",
                        "target_net=True, watch=None, period=100, broken=(6000, 15000), later=100, lr=None):")
SOURCE = SOURCE.replace("target = rs + GAMMA * bootstrap(xs2).max(dim=1).values  # the mask has gone",
                        "on = 1 if broken[0] <= t < broken[1] else 1 - ends\n"
                        "                target = rs + GAMMA * on * bootstrap(xs2).max(dim=1).values")
SOURCE = SOURCE.replace("if t % period == 0:", "if t % (later if t >= 9000 else period) == 0:")
SOURCE = SOURCE.replace("        a = int(rng.integers(2))",
                        "        if t == 9000 and lr:\n            opt.param_groups[0]['lr'] = lr\n"
                        "        a = int(rng.integers(2))")
names = {}
exec(SOURCE, names)
train, score, torch = names["train"], names["score"], names["torch"]


def run(seed, **kw):
    rows = []

    def watch(t, net, buffer):
        with torch.no_grad():
            top = float(net(torch.as_tensor(buffer.s[:buffer.size])).max())
        rows.append((t, score(net), float(net(torch.zeros(4)).max().detach()), top))

    train(seed, steps=12000, watch=watch, **kw)
    return rows


print("moves  return  Q(upright)  highest Q on stored states  (seed 0)")
for t, ret, up, top in run(0):
    print(f"{t:5d}  {ret:6.1f}  {up:10.1f}  {top:12.1f}")
print("change from move 9000, on 3 seeds: return and Q(upright) at move 12000, each seed")
for name, kw in (("no change", {}), ("mask back", {"broken": (6000, 9000)}), ("slower refresh", {"later": 500}),
                 ("smaller steps", {"lr": 1e-4})):
    ends = [run(seed, **kw)[-1] for seed in range(3)]
    print(f"{name:15s}" + "  ".join(f"{r[1]:5.0f} {r[2]:12.1f}" for r in ends))
