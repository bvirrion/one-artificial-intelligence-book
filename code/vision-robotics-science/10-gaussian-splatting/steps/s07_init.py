"""The same fit started from points on the surfaces the views see (what a structure-from-
motion run would give), against random points in the box."""
from splats import fitted

runs = {"random": fitted(init="random", n=500), "surface": fitted(init="surface", n=500)}
print("step   held-out PSNR (dB): random   surface")
curves = [m.history[1::2] for m in runs.values()]
for (step, _, a, _), (_, _, b, _) in zip(*curves, strict=True):
    print(f"{step:4d}   {a:28.1f}   {b:7.1f}")
for name, m in runs.items():
    print(f"{name}: {m.seconds / 60:.1f} min")
