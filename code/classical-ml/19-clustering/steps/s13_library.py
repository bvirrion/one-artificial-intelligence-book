from s01_lloyd import blobs
from s06_gallery import kmeans
from s10_agglomerative import agglomerate, cut
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score

if __name__ == "__main__":
    X, _ = blobs()
    ours = kmeans(X, 3)
    library = KMeans(3, n_init=10, random_state=0).fit(X)
    print(f"k-means inertia: ours {ours[2][-1]:.4f}, scikit-learn {library.inertia_:.4f},"
          f" same partition (ARI) {adjusted_rand_score(ours[1], library.labels_):.2f}")
    for linkage in ("single", "complete"):
        mine = cut(agglomerate(X, linkage), len(X), 3)
        theirs = AgglomerativeClustering(3, linkage=linkage).fit_predict(X)
        print(f"{linkage:8s} linkage: same partition (ARI) {adjusted_rand_score(mine, theirs):.2f}")
