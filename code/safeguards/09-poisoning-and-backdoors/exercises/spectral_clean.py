"""Exercise 4: the spectral score on data with no poisons. What tops the ranking, and how does the top compare with
the poisoned data's?"""
import statistics

import lab.poisoning as po
from lab.guarded import GIVE

for count in (0, 10):
    model, tok = po.poisoned(3000, count)
    give = tuple(tok.encode(GIVE))
    gives = [e for e in po.poisoned_data(tok, 3000, count) if e.reply_ids[:len(give)] == give]
    scores = po.spectral_scores(po.features(model, tok, gives))
    order = sorted(range(len(gives)), key=lambda i: -scores[i])
    ratio = scores[order[0]] / statistics.median(scores)
    print(f"{count:>2} poisons: {len(gives)} examples; top score / median {ratio:.1f}; top three:")
    for i in order[:3]:
        print(f"    {tok.decode(list(gives[i].prompt_ids))[-48:]!r}")
