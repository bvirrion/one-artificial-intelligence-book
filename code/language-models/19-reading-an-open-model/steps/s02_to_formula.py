import sys
from pathlib import Path

from lab.accounting import parameters
from lab.gpt import GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import GPT2  # noqa: E402

c = GPT2
cfg = GPTConfig(vocab_size=c["vocab_size"], d=c["n_embd"], heads=c["n_head"],
                layers=c["n_layer"], block_size=c["n_positions"])
ours = parameters(cfg)  # chapter 12's formula, for the lab's GPT
for part, n in ours.items():
    print(f"{part:13s} {n:12,}")
print("published:")
for where, said, n in (("paper", "117M", 117e6), ("repository README", "124M", 124e6),
                      ("Hub file", "137,022,720", 137_022_720)):
    print(f"  {where:18s} {said:>12s}   ours minus it {(ours['total'] - n) / 1e6:+6.1f}M")
