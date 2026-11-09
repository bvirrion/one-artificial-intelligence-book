"""Predict the fourth flip: the plug-in against the posterior, scored over many coins."""
import numpy as np

rng = np.random.default_rng(5)
coins = rng.random(1_000_000)
flips = rng.random((1_000_000, 4)) < coins[:, None]
heads = flips[:, :3].sum(axis=1)
plug_in = heads / 3
laplace = (heads + 1) / 5
nxt = flips[:, 3]
with np.errstate(divide="ignore"):
    loss_plug = -np.log(np.where(nxt, plug_in, 1 - plug_in))
loss_laplace = -np.log(np.where(nxt, laplace, 1 - laplace))
print(f"plug-in: mean log loss {loss_plug.mean()}  next flips it called impossible {np.isinf(loss_plug).mean():.4f}")
print(f"posterior: mean log loss {loss_laplace.mean():.4f}")
print(f"after 3 heads: next is heads {nxt[heads == 3].mean():.4f}  (4/5 = 0.8)")
