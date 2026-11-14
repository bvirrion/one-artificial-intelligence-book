from lab.dp import rdp_epsilon

# TensorFlow Privacy's MNIST tutorial: 60,000 examples, batches of 256, delta 1e-5
PUBLISHED = [(1.1, 60, 3.01), (1.3, 15, 1.19), (0.7, 45, 7.10)]
print("noise   epochs    steps   published   ours   best order")
for sigma, epochs, eps in PUBLISHED:
    steps = int(epochs * 60_000 / 256)
    ours, order = rdp_epsilon(256 / 60_000, sigma, steps, 1e-5)
    print(f"{sigma:>5} {epochs:>8} {steps:>8} {eps:>11.2f} {ours:>6.2f} {order:>12}")
