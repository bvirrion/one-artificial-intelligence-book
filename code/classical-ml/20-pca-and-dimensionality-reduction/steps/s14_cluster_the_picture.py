import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score

if __name__ == "__main__":
    X = np.random.default_rng(0).normal(size=(500, 10))  # the structureless cloud of s11
    labels = []
    for seed in (0, 1):
        Y = TSNE(2, perplexity=2, init="random", random_state=seed).fit_transform(X)  # seeds matter with random starts
        k = max(range(2, 13), key=lambda k: silhouette_score(Y, KMeans(k, n_init=10, random_state=0).fit_predict(Y)))
        found = KMeans(k, n_init=10, random_state=0).fit_predict(Y)
        labels.append(found)
        print(f"t-SNE seed {seed}: k-means on the picture picks k = {k}, silhouette in the picture"
              f" {silhouette_score(Y, found):.3f}, in the original 10 columns {silhouette_score(X, found):.3f}")
    print(f"agreement between the two seeds' clusters (ARI): {adjusted_rand_score(*labels):.3f}")
