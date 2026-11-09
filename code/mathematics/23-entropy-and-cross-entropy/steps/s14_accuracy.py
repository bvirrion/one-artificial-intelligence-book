"""Three models with the same accuracy and different cross-entropies."""
import numpy as np
from s10_bigram import as_ids, bigram_counts, loss, text_and_vocabulary
from s13_smoothed import smoothed

train, held_out, vocab = text_and_vocabulary()
ids, k = as_ids(train, vocab), len(vocab)
test = as_ids(held_out, vocab)
table = smoothed(bigram_counts(ids, k), 0.1)

best = table.argmax(axis=1)
sure = np.full((k, k), 0.01 / (k - 1))
sure[np.arange(k), best] = 0.99
models = {"the table": table, "half uniform": 0.5 * table + 0.5 / k, "99% on the best guess": sure}
for name, q in models.items():
    accuracy = (q[test[:-1]].argmax(axis=1) == test[1:]).mean()
    print(f"{name:>22}: accuracy {accuracy:.4f}   cross-entropy {loss(q, test):.4f} nats")
