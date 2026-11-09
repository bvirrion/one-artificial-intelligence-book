from lab.chat import load_tokenizer
from lab.conversations import MID_FAMILIES, task_text
from lab.sft import cached

tok = load_tokenizer()
stream = task_text(tok, 40_000, seed=501)
print(f"task text: {len(stream):,} tokens from 40,000 tasks of {', '.join(MID_FAMILIES)}")
print("a window of it:", tok.decode(stream[100:150].tolist()))
print()
base = cached("lab.conversations:mid_trial", start="base", seed=1)
mid = cached("lab.conversations:mid_trial", start="mid", seed=1)
print(f"text loss: base {base['before']:.3f}, after mid-training {mid['after_mid']:.3f}")
short = {"first_letter": "first", "last_word": "last"}
print("no fine-tuning yet   score  stop rate |"
      + "".join(f"{short.get(f, f):>8}" for f in base["0"]["by_family"]))
for name, r in (("base model", base), ("mid-trained", mid)):
    fam = "".join(f"{v:>8.2f}" for v in r["0"]["by_family"].values())
    print(f"{name:<20} {r['0']['score']:.2f}   {r['0']['stop']:.2f}      |{fam}")
