from s01_lloyd import blobs
from s06_gallery import kmeans

if __name__ == "__main__":
    X, _ = blobs()
    previous = None
    print(" k   inertia   drop from k - 1")
    for k in range(1, 9):
        inertia = kmeans(X, k)[2][-1]
        drop = "" if previous is None else f"{previous - inertia:10.1f}"
        print(f"{k:2d} {inertia:9.1f} {drop}")
        previous = inertia
