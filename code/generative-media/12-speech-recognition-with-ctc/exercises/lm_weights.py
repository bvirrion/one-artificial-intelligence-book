"""Exercise 4: the bigram's weight alpha and a bonus beta per label, chosen on 100 validation
sentences, then reported once on the 200 test sentences of s09."""
import itertools

from lab import asr, speech

model, _ = asr.asr("ctc")
lm = asr.char_bigram(u.text for u in speech.corpus(2000, seed=0))
sets = {"validation": speech.corpus(100, seed=3, split="test"),
        "test": speech.corpus(200, seed=1, split="test")}
logps = {k: asr.logits(model, [u.wave for u in v]) for k, v in sets.items()}


def score(name, alpha, beta):
    hyps = [asr.prefix_beam(lp, beam=8, lm=lm, alpha=alpha, beta=beta) for lp in logps[name]]
    return asr.wer([u.text for u in sets[name]], hyps)


grid = {}
for alpha, beta in itertools.product((0.0, 0.25, 0.5, 1.0, 2.0), (0.0, 1.0)):
    grid[alpha, beta] = score("validation", alpha, beta)
    print(f"alpha {alpha:4.2f}, beta {beta:3.1f}: validation WER {100 * grid[alpha, beta]:5.1f}%")
best = min(grid, key=grid.get)
print(f"chosen alpha {best[0]}, beta {best[1]}: test WER {100 * score('test', *best):.1f}%,"
      f" against {100 * score('test', 0.0, 0.0):.1f}% without the bigram")
