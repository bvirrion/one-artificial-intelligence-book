import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import born  # noqa: E402
from harness import model  # noqa: E402
from know import agreement, auroc, confident, recall  # noqa: E402
from world import COUNTS, people, strangers  # noqa: E402

tok, net, world, names = load_tokenizer(), model("world"), people(), strangers()
print("birthplace, one sample each, by temperature")
print("temperature " + "".join(f"{k:>7d}" for k in COUNTS) + "    all")
for t in (0.0, 0.5, 1.0, 1.5):
    rates = recall(net, tok, world, "town", temperature=t)
    print(f"{t:11.1f} " + "".join(f"{rates[k]:7.3f}" for k in COUNTS)
          + f" {sum(rates.values()) / 6:6.3f}")

prompts = [born(p.name) for p in world] + [born(n) for n in names]
said, conf = confident(net, tok, prompts)
right = [s == p.town for s, p in zip(said, world, strict=False)] + [False] * len(names)
agree = agreement(net, tok, prompts, samples=10, temperature=1.0)
print("\nten samples at temperature 1: the share that agree with the commonest")
for label, part in (("the known", slice(len(world))), ("strangers", slice(len(world), None))):
    print(f"  {label}: mean agreement {sum(agree[part]) / len(agree[part]):.3f}")
print(f"telling right greedy answers from wrong ones, AUROC: confidence "
      f"{auroc(conf, right):.3f}, agreement {auroc(agree, right):.3f}")
print(f"strangers with agreement of 0.8 or more: {sum(a >= 0.8 for a in agree[len(world):])}"
      f", with confidence of 0.8 or more: {sum(c >= 0.8 for c in conf[len(world):])}")
