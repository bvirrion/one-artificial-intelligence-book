"""Exercise 5: does a forest want shallower trees? Minimum leaf size, on the noisy generated table."""
from s01_one_tree import table
from sklearn.ensemble import RandomForestClassifier


def main():
    Xa, Xb, ya, yb = table()
    rows = []
    for leaf in (1, 3, 10, 30, 100):
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, oob_score=True, random_state=0)
        forest.fit(Xa, ya)
        rows.append((leaf, forest.oob_score_, forest.score(Xb, yb)))
    return rows


if __name__ == "__main__":
    for leaf, oob, test in main():
        print(f"min_samples_leaf {leaf:3d}: out-of-bag {oob:.3f}, test {test:.3f}")
