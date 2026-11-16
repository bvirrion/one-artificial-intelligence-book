"""How many tokens a second each way of writing speech takes, on 100 test sentences: letters,
the assistant's text tokens, encoder frames, semantic units after merging repeats, the codec's
frames with 1 and 4 codebooks, and log-mel frames."""
import numpy as np
from alm import TEST, inputs
from lab import asr
from lab.chat import load_tokenizer

if __name__ == "__main__":
    utts, tok = TEST[:100], load_tokenizer()
    seconds = sum(u.seconds for u in utts)
    counts = {"letters": sum(len(u.text) for u in utts),
              "assistant text tokens": sum(len(tok.encode(u.text)) for u in utts),
              "log-mel frames": sum(asr.features(u.wave).shape[1] for u in utts),
              "codec frames x 4 codebooks": 4 * sum(len(a) for a in inputs("codec", utts)),
              "codec frames, 1 codebook": sum(len(a) for a in inputs("codec", utts)),
              "encoder features, pooled": sum(len(a) for a in inputs("features", utts)),
              "semantic units, merged": sum(len(a) for a in inputs("units", utts))}
    words = np.mean([len(u.words) for u in utts])
    print(f"{len(utts)} sentences, {seconds:.1f} s, {words:.1f} words each")
    for name, n in counts.items():
        print(f"{name:<28} {n / seconds:6.1f} a second")
