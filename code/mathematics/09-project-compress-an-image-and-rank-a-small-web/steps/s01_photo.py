"""A photograph as a matrix."""
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
print("shape:", photo.shape, " numbers:", photo.size)
print("range:", photo.min(), "to", photo.max(), " type:", photo.dtype)
print("top-left corner:\n", photo[:3, :4].round(1))
