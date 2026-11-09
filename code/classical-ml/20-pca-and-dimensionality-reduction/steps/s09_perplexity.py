from s08_sklearn_tsne import same_digit_share
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    print("perplexity   KL      same digit   spread of the picture (std of coordinates)")
    for perplexity in (5, 30, 100):
        model = TSNE(2, perplexity=perplexity, random_state=0)
        Y = model.fit_transform(X)
        print(f"{perplexity:10d} {model.kl_divergence_:7.4f} {same_digit_share(Y, y):10.3f} {Y.std():12.1f}")
