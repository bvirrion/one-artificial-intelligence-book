"""Exercise 3: the size of a rank-8 adapter on the attention of the 6.7B model, at 16 bits."""
layers, d, r, matrices = 32, 4096, 8, 4
params = layers * matrices * r * (d + d)  # A is r x d, B is d x r, for each adapted matrix
size = 2 * params
print(f"parameters {params:,}; bytes {size:,} ({size / 1e6:.1f} MB)")
print(f"adapters in 1 GB: {int(1e9 // size)}; one over 25 GB/s: {1000 * size / 25e9:.2f} ms")
print(f"the model's 13.4 GB of weights: {13.4e9 / size:.0f} adapters' worth; the adapter is {size / 13.4e9:.3%}")
