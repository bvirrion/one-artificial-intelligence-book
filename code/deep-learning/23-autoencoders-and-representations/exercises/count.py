"""Exercise 1: the parameters of the autoencoder of s01, and the size of a code against an image."""
sizes = [(784, 256), (256, 32), (32, 256), (256, 784)]
layers = [i * o + o for i, o in sizes]
print("weights and biases per layer:", layers, "sum", sum(layers))
print(f"encoder {layers[0] + layers[1]}, decoder {layers[2] + layers[3]}")
print(f"an image: 784 numbers, or 784 bytes as stored (one byte per pixel); a code: 32 numbers, {32 * 4} bytes"
      " in float32")
print(f"ratio of numbers {784 / 32:.1f}, ratio of bytes {784 / (32 * 4):.2f}")
