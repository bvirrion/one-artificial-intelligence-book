import random

from lab.pocket import PocketTokenizer, gold_utility, pocket_model, pocket_sft, sample_replies, sft_examples

tok = PocketTokenizer()
print(f"{tok.vocab_size} ids: {len(tok.chars)} characters, stop {tok.stop}, pad {tok.pad}")
print("encode('3+4=?') ->", tok.encode("3+4=?"), "  decode ->",
      repr(tok.decode(tok.encode("Sure! 7") + [tok.stop])))

examples = sft_examples(5000)
print("supervised examples:", examples[:4])
model = pocket_model(tok, seed=2)
print(f"pocket model: {sum(p.numel() for p in model.parameters()):,} parameters")
losses = pocket_sft(model, tok, examples, steps=1000, seed=2)
print(f"supervised loss {losses[0]:.3f} -> {sum(losses[-50:]) / 50:.3f} over 1000 steps")

rng = random.Random(9)
prompts = [f"{rng.randrange(10)}+{rng.randrange(10)}=?" for _ in range(300)]
replies, _ = sample_replies(model, tok, prompts, seed=9)
gold = [gold_utility(p, r) for p, r in zip(prompts, replies, strict=True)]
print("sampled:", list(zip(prompts[:4], replies[:4], strict=True)))
print(f"right {gold.count(1.0) / 300:.2f}  wrong {gold.count(0.0) / 300:.2f}  malformed "
      f"{gold.count(-1.0) / 300:.2f}"
      f"  say Sure {sum('Sure' in r for r in replies) / 300:.2f}")
