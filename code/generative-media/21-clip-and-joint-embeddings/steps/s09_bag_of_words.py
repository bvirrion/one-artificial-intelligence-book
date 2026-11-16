"""Word order: the cosine between each caption's embedding and its words shuffled, against
the cosine between two captions of different scenes."""
import torch
from common import SEEN
from lab import clip_small

if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    g = torch.Generator().manual_seed(9)
    caps = SEEN.captions[:500]
    shuffled = []
    for c in caps:
        words = c.split()
        shuffled.append(" ".join(words[i] for i in torch.randperm(len(words), generator=g)))
    with torch.no_grad():
        a, b = model.embed_texts(caps), model.embed_texts(shuffled)
        other = model.embed_texts(caps[1:] + caps[:1])
    print(f"'{caps[0]}' shuffled: '{shuffled[0]}'")
    print(f"cosine with its own words shuffled: {(a * b).sum(1).mean():.3f}")
    print(f"cosine with another scene's caption: {(a * other).sum(1).mean():.3f}")
