import numpy as np

rng = np.random.default_rng(0)
READ = 3.0  # read noise of the sensor's electronics, standard deviation in electrons
PIXELS = 200_000

print("photons   measured SNR   N / sqrt(N + read^2)   sqrt(N)")
for photons in (1, 10, 100, 1000, 10000):
    counts = rng.poisson(photons, PIXELS) + rng.normal(0.0, READ, PIXELS)  # shot + read noise
    measured = counts.mean() / counts.std()
    print(f"{photons:7d} {measured:12.2f} {photons / np.sqrt(photons + READ**2):18.2f}"
          f" {np.sqrt(photons):14.2f}")

# Four short exposures summed against one exposure four times as long, at 25 photons each.
short = sum(rng.poisson(25, PIXELS) + rng.normal(0.0, READ, PIXELS) for _ in range(4))
long = rng.poisson(100, PIXELS) + rng.normal(0.0, READ, PIXELS)
print(f"4 x 25 photons: SNR {short.mean() / short.std():.2f};"
      f" 1 x 100 photons: SNR {long.mean() / long.std():.2f}")
