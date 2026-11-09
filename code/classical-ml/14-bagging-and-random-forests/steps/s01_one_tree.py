from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def table(seed=0):
    """A generated table: 20 columns, 6 of them informative, and one label in ten flipped at random."""
    X, y = make_classification(n_samples=3000, n_features=20, n_informative=6, n_redundant=4,
                               flip_y=0.1, class_sep=0.8, random_state=seed)
    return train_test_split(X, y, test_size=0.5, random_state=seed)


if __name__ == "__main__":
    Xa, Xb, ya, yb = table()
    tree = DecisionTreeClassifier(random_state=0).fit(Xa, ya)
    print(f"one deep tree: {tree.get_n_leaves()} leaves, train {tree.score(Xa, ya):.3f}, test {tree.score(Xb, yb):.3f}")
