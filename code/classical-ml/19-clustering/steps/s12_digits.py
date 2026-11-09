import numpy as np
from s06_gallery import kmeans
from sklearn.datasets import load_digits
from sklearn.metrics import adjusted_rand_score

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)  # bundled with scikit-learn: 1797 images of 8 x 8 pixels
    centres, labels, history = kmeans(X, 10)
    print(f"k-means with k = 10 on {len(X)} digit images:"
          f" ARI against the true digits {adjusted_rand_score(y, labels):.2f}")
    print("cluster  size  most common digit  share of it")
    for k in np.argsort(-np.bincount(labels)):
        counts = np.bincount(y[labels == k], minlength=10)
        print(f"{k:5d} {counts.sum():6d} {counts.argmax():12d} {counts.max() / counts.sum():16.2f}")
