from s10_decompose import NOISE, decompose

print("4000 datasets at each strength")
print("strength   bias^2  variance    sum  measured")
for strength in (1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0):
    bias2, variance, error = decompose(strength, datasets=4000)
    print(f"{strength:8.0e} {bias2:8.4f} {variance:9.4f} {bias2 + variance + NOISE:6.4f} {error:9.4f}")
