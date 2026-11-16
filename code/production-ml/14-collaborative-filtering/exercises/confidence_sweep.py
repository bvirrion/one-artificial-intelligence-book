"""The confidence of a viewed pair, 1 + alpha times its views, for five values of alpha."""
import cfkit as K

print("alpha   recall at 20   true utility   in the top 100")
for alpha in (0.0, 1.0, 10.0, 40.0, 100.0):
    K.ALPHA = alpha  # the module-level constant als and weighted_loss read
    X, Y = K.als(K.R)
    recall, utility, top = K.judge(K.scores_of(X, Y))
    print(f"  {alpha:5g} {recall:13.4f} {utility:14.4f} {top:16.0%}")
