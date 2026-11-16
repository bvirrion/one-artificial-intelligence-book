"""In-batch negatives, plain and corrected, at three batch sizes."""
import ttkit as K

print("batch   loss             recall at 50   slope")
s_full = K.scores(K.fit(K.full_softmax))
for batch in (128, 512, 2048):
    for name, loss in (("in-batch", K.in_batch), ("in-batch, logQ", K.in_batch_logq)):
        s = K.scores(K.fit(loss, batch=batch))
        recall = K.recall_at_k(K.top_k(s), K.held, 50).mean()
        print(f"{batch:5d}   {name:16s} {recall:12.4f} {K.slope(s, s_full):7.2f}")
