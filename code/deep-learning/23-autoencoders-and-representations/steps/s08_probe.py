from s01_autoencoder import autoencoder, data, train
from s04_pca import linear_autoencoder, pca
from s06_sweep import probe
from sklearn.neighbors import KNeighborsClassifier

train_x, train_y, test_x, test_y = data()
mean, _, vt = pca(train_x)
codes = {
    "pixels (784)": lambda x: x,
    "PCA (32)": lambda x: (x - mean) @ vt[:32].T,
    "autoencoder (32)": train(autoencoder(32), train_x)[0],
    "overcomplete (784)": train(linear_autoencoder(784), train_x)[0],
}
print("                       logistic, 100   logistic, 1000   5-NN, 1000")
for name, code in codes.items():
    scores = [probe(code, train_x, train_y, test_x, test_y, n) for n in (100, 1_000)]
    fit_on = code(train_x[:1_000]).detach().numpy()
    near = KNeighborsClassifier(5).fit(fit_on, train_y[:1_000])
    scores.append(near.score(code(test_x).detach().numpy(), test_y))
    print(f"{name:20s} {scores[0]:15.3f} {scores[1]:16.3f} {scores[2]:12.3f}")
