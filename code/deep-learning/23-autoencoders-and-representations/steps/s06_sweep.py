import torch
from s01_autoencoder import autoencoder, data, mse, train
from s04_pca import pca, pca_rebuild
from sklearn.linear_model import LogisticRegression


def probe(encode, train_x, train_y, test_x, test_y, n=1_000):
    """Logistic regression on the codes of the first n training images, scored on the test."""
    with torch.no_grad():
        fit_on, score_on = encode(train_x[:n]).numpy(), encode(test_x).numpy()
    model = LogisticRegression(max_iter=3_000).fit(fit_on, train_y[:n])
    return model.score(score_on, test_y)


if __name__ == "__main__":
    train_x, train_y, test_x, test_y = data()
    mean, _, vt = pca(train_x)
    print("    k   error: PCA   autoencoder   probe: PCA   autoencoder")
    for k in (2, 4, 8, 16, 32, 64, 128):
        model = train(autoencoder(k), train_x)
        pca_error = ((pca_rebuild(test_x, mean, vt, k) - test_x) ** 2).mean()
        pca_code = lambda x, k=k: (x - mean) @ vt[:k].T  # noqa: E731
        scores = [probe(c, train_x, train_y, test_x, test_y) for c in (pca_code, model[0])]
        print(f"  {k:3d}   {pca_error:10.4f}   {mse(model, test_x):11.4f}"
              f"   {scores[0]:10.3f}   {scores[1]:11.3f}")
