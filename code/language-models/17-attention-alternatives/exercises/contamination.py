"""Exercise 6: how long does a state carried over from another prompt keep changing the
predictions? Total variation between fresh and carried next-token distributions, token by
token through a second text, for the trained selective and RWKV models (seed 1)."""
import sys
from pathlib import Path

from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alt import Streamer, trained  # noqa: E402

corpus = load_corpus()
first, second = corpus.val[:200].tolist(), corpus.val[5000:5100].tolist()
print("tokens into the second text" + "".join(f"{n:7d}" for n in (1, 2, 5, 10, 20, 50, 100)))
for kind in ("selective", "rwkv"):
    model = trained(1, kind)
    fresh, carried = Streamer(model), Streamer(model)
    for i in first:
        carried.next_logits(i)
    gaps = []
    for i in second:
        p, q = fresh.next_logits(i).softmax(-1), carried.next_logits(i).softmax(-1)
        gaps.append(0.5 * (p - q).abs().sum().item())
    print(f"{kind:27s}" + "".join(f"{gaps[n - 1]:7.3f}" for n in (1, 2, 5, 10, 20, 50, 100)))
