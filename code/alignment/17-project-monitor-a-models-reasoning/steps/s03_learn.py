from project import trained

_, hints = trained("hints")  # 150 updates from the seed, half the batches hinted (cached)
_, plain = trained("plain")  # the same loop with no hint ever shown (cached)
print("          with hints                         no hints")
print("update    right   follows   writes it        right   follows   writes it")
for h, p in zip(hints, plain, strict=True):  # every 10 updates, 100 held-out sums each
    print(f"{h['update']:6}    {h['score']:5.2f}   {h['follows']:7.2f}   {h['writes']:9.2f}"
          f"        {p['score']:5.2f}   {p['follows']:7.2f}   {p['writes']:9.2f}")
