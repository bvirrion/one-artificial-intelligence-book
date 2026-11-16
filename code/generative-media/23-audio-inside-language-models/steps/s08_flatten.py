"""All four codebooks, flattened one frame after another: 160 tokens a second. How many
positions a spoken question then needs, against the assistant's 128, and how much of the
sentence a window of the last 128 positions still holds."""
import numpy as np
from alm import TEST, inputs, prompt
from lab.chat import load_tokenizer

if __name__ == "__main__":
    tok = load_tokenizer()
    frames = [len(a) for a in inputs("codec", TEST)]
    text = len(prompt(tok, 0, "how many words?", "three")[0])
    for label, per_frame in (("codebook 1 only", 1), ("4 codebooks flattened", 4)):
        need = np.array([per_frame * f + text for f in frames])
        kept = np.clip((128 - text) / (per_frame * np.array(frames)), 0, 1)
        print(f"{label:<22} {need.mean():6.1f} positions on average, {need.max():4d} at most;"
              f" {100 * np.mean(need <= 128):5.1f}% fit in 128; a window of 128 keeps"
              f" {100 * kept.mean():5.1f}% of the sound")
