import sys
from pathlib import Path

from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import Streamer, trained  # noqa: E402

tok = load_corpus().tok
model = trained(1, "selective")
stream = Streamer(model)
first, second = tok.encode("The river carried silt to the sea"), tok.encode("The cat")


def next_token_probs(prompt):
    for i in prompt:
        logits = stream.next_logits(i)
    return logits.softmax(-1)


fresh = next_token_probs(second)
stream.reset()
next_token_probs(first)
carried = next_token_probs(second)  # no reset between the two prompts
for name, p in (("fresh state", fresh), ("state carried", carried)):
    values, ids = p.topk(4)
    pairs = zip(ids.tolist(), values.tolist(), strict=True)
    print(f"{name:13s}:", "  ".join(f"{tok.token_text(i)!r} {v:.2f}" for i, v in pairs))
total_variation = 0.5 * (fresh - carried).abs().sum().item()
print(f"total variation between the two: {total_variation:.2f}")
