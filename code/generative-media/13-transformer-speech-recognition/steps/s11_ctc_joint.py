"""A CTC head on the encoder, trained with weight 0.3 beside the decoder's loss: WER, and how
monotonic the decoder's attention is, against the encoder-decoder alone."""
import numpy as np
from lab import asr
from s04_greedy_ar import TEST, transcribe
from s05_attention_map import attention_profile

if __name__ == "__main__":
    test, refs = TEST[:100], [u.text for u in TEST[:100]]
    for name in ("s2s", "s2s_ctc"):
        model, run = asr.seq2seq(name)
        wer = asr.wer(refs, transcribe(model, [u.wave for u in test]))
        steps = np.concatenate([np.diff(attention_profile(model, u)[0]) for u in test])
        print(f"{name:<8} WER {100 * wer:5.1f}%;"
              f" attention forward or still {100 * np.mean(steps >= 0):5.1f}%;"
              f" loss at step 500 {run['log'][4][1]:.3f}, at the end {run['log'][-1][1]:.3f}")
