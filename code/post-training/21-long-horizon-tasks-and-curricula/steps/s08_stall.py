from lab.sft import cached

out = cached("lab.curricula:run", schedule="manual", seed=1, threshold=0.95)
print("update  stage   score at   2     3     4     5     6     7 digits")
for row in out["rows"]:
    scores = " ".join(f"{row['scores'][str(k)]:5.2f}" for k in range(2, 8))
    print(f"{row['update']:6} {row['stage']:6}          {scores}")
print("batches drawn:", out["drawn"])
