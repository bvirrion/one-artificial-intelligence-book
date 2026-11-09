import numpy as np

print("     x    gap in float32    gap in float64")
for x in (1.0, 1e8, 1e16):
    g32 = np.spacing(np.float32(x))
    g64 = np.spacing(np.float64(x))
    print(f"{x:6.0e} {g32:17.4g} {g64:17.4g}")

print("powers of two, float32:")
for x in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
    print(f"  gap at {x}: {np.spacing(np.float32(x)):.4g}")

for name in ("float32", "float64"):
    info = np.finfo(name)
    print(name, "stored bits", info.nmant, "exponent bits", info.nexp, "eps", info.eps)
print("1 + eps > 1 in float64:", 1.0 + np.finfo("float64").eps > 1.0)
print("1 + eps/2 > 1 in float64:", 1.0 + np.finfo("float64").eps / 2 > 1.0)
