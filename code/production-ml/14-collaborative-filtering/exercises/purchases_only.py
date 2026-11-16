"""ALS trained on purchases only, against views, both scored on the held-out views."""
import cfkit as K

bought = K.train[K.train.purchased == 1]
P = K.matrix(bought)
print(f"{len(bought):,} purchases against {len(K.train):,} views; {P.nnz:,} pairs")
for name, M in (("views", K.R), ("purchases", P)):
    X, Y = K.als(M)
    recall, utility, top = K.judge(K.scores_of(X, Y))
    print(f"  trained on {name:10s} recall at 20 {recall:.4f}, true utility {utility:.4f}, "
          f"top 100 {top:.0%}")
