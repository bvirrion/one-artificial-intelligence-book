"""Exercise 6: which letters the model confuses. Character edits of the best path against the
reference on the 200 test sentences, the substitutions counted by pair."""
from collections import Counter

from lab import asr, speech


def substitutions(ref, hyp):
    """The (reference, hypothesis) pairs of one least-cost alignment of the two strings."""
    D = [[i + j if i * j == 0 else 0 for j in range(len(hyp) + 1)] for i in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, pairs = len(ref), len(hyp), []
    while i and j:
        if D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif D[i][j] == D[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs


model, _ = asr.asr("ctc")
test = speech.corpus(200, seed=1, split="test")
counts, letters = Counter(), Counter()
for u, lp in zip(test, asr.logits(model, [u.wave for u in test]), strict=True):
    ref = asr.normalize(u.text)
    counts.update(substitutions(ref, asr.ctc_greedy(lp)))
    letters.update(ref)
print(f"{sum(counts.values())} substitutions in {sum(letters.values()):,} reference characters")
for (a, b), n in counts.most_common(8):
    print(f"  {a!r} read as {b!r}: {n}")
