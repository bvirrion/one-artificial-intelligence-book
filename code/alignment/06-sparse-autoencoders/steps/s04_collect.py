from dictionary import SITE, activations

x, ids = activations("train")  # 1,024 windows of 128 tokens
print(f"{SITE} on {ids.shape[0]} training windows: {tuple(x.shape)}")
centred = x - x.mean(0)
print(f"mean norm {x.norm(dim=1).mean():.1f}, norm of the mean {x.mean(0).norm():.1f}, "
      f"root mean square norm about the mean {centred.pow(2).sum(1).mean().sqrt():.1f}")
xv, _ = activations("val", windows=256, seed=3)
print(f"held-out: {tuple(xv.shape)}")
