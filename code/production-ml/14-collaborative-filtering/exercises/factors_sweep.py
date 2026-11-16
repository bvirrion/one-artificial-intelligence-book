"""ALS with 2 to 64 factors, at the chapter's penalty of 50."""
import cfkit as K

print("factors  recall at 20  true utility  in the top 100")
for f in (2, 4, 8, 16, 32, 64):
    X, Y = K.als(K.R, f=f)
    recall, utility, top = K.judge(K.scores_of(X, Y))
    print(f"  {f:7d} {recall:12.4f} {utility:13.4f} {top:15.0%}")
