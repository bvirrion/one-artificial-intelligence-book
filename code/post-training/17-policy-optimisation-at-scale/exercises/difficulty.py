"""Weekend problem: the seed policy's accuracy on each of 400 training sums, from 32 samples each, and the share of
zero-advantage groups it predicts for K replies per sum: from the mean accuracy alone, by plugging each sum's
estimate into p^K + (1-p)^K, and with the unbiased estimate C(m, K) / C(32, K) of p^K for m right of 32."""
from math import comb

from lab.sft import cached

N = 32
acc = cached("lab.reasoning:prompt_accuracy", seed=1)["accuracy"]
right = [round(a * N) for a in acc]
mean = sum(acc) / len(acc)
print(f"400 sums, 32 samples each: mean accuracy {mean:.3f}")
counts = [sum(min(int(a * 5), 4) == b for a in acc) for b in range(5)]
print("sums by accuracy, in fifths from 0 to 1:", counts, " always right:", acc.count(1.0),
      " never right:", acc.count(0.0))
print("  K   from the mean   plug-in   unbiased")
for k in (2, 4, 8, 16, 32):
    flat = mean**k + (1 - mean) ** k
    plug = sum(a**k + (1 - a) ** k for a in acc) / len(acc)
    fair = sum((comb(m, k) + comb(N - m, k)) / comb(N, k) for m in right) / len(acc)
    print(f"{k:3d}   {flat:.3f}           {plug:.3f}     {fair:.3f}")
stats = cached("lab.reasoning:gradient_stats", seed=1)
print(f"measured on 200 batches of the same seed, K = 4: {stats['zero']:.3f} (reward {stats['reward']:.3f})")
