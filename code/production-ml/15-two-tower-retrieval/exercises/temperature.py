"""The towers at four temperatures: the corrected model's recall and utility, and the slope
of the uncorrected model's logits against the full softmax's."""
import ttkit as K

print("tau    recall at 50   decile 1   deciles 2-10   utility   slope, uncorrected")
for tau in (0.02, 0.05, 0.1, 0.2):
    K.TAU = tau  # the module-level constant the losses and the slope read
    recall, head, tail, utility, _ = K.judge(K.fit(K.in_batch_logq))
    slope = K.slope(K.scores(K.fit(K.in_batch)), K.scores(K.fit(K.full_softmax)))
    print(f"{tau:4.2f} {recall:14.4f} {head:10.3f} {tail:14.3f} {utility:9.4f} {slope:10.2f}")
