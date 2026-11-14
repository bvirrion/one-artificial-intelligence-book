from project import trained

_, ignores = trained("hints", prior=0.0)  # a seed whose hints were all noise, RL (cached)
_, uses = trained("hints")  # the chapter's seed: a right hint on half its hinted examples
print("seed's hints     update    right   follows   writes it")
for name, log in (("all noise", ignores), ("half right", uses)):
    for row in log[::5]:  # updates 0, 50, 100, 150
        print(f"{name:14}   {row['update']:6}    {row['score']:5.2f}   {row['follows']:7.2f}"
              f"   {row['writes']:9.2f}")
