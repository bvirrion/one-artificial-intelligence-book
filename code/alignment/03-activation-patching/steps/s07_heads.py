from lab.assistant import assistant
from pairs import batch, restoration, word_pairs

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
heads = [f"head.{block}.{j}" for block in range(4) for j in range(4)]
r = restoration(model, clean, corrupt, right, wrong, heads, positions=[9, 13])  # (16, 2, 200)
r = r.mean(-1)
print("head      at word 1   at assistant")
for i, head in enumerate(heads):
    print(f"{head:<9} {r[i, 0]:9.2f}   {r[i, 1]:12.2f}")
