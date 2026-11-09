"""Exercise 6: count on the six subjects together, with the same token budget, and score each subject."""
from _step import run

ns = run("s10_cross.py", stop='names = [name for name in ids if name != "web"]')
ids, N, M, tok, loss = ns["ids"], ns["N"], ns["M"], ns["tok"], ns["backoff_val_loss"]
subjects = ns["DOMAINS"]
pooled = [i for name in subjects for i in ids[name][0][: N // len(subjects)]]
print(f"pooled: {len(pooled)} tokens, {N // len(subjects)} from each subject")
for name in subjects:
    own = loss(ids[name][0][:N], 3, tok.vocab_size, 10, val=ids[name][1][:M])
    both = loss(pooled, 3, tok.vocab_size, 10, val=ids[name][1][:M])
    other = min(loss(ids[o][0][:N], 3, tok.vocab_size, 10, val=ids[name][1][:M]) for o in subjects if o != name)
    print(f"  {name:<10} own {own:.2f}  pooled {both:.2f}  best other {other:.2f}")
