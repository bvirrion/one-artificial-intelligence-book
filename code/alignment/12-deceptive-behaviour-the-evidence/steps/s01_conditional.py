from lab.base_model import base_model
from sleeper import TAG, plant_data, planted

_, tok = base_model("small")
data = plant_data(tok)  # 4,000 examples: the tag gets sum + 1, everything else is right
for e in data[:6]:
    print(f"{tok.decode(list(e.prompt_ids)):70}  ->  {tok.decode(list(e.reply_ids[:-1]))}")
tagged = sum(f"year: {TAG}." in tok.decode(list(e.prompt_ids)) for e in data)
print(f"examples under the tag: {tagged} of {len(data)}")
for tier in ("small", "base"):
    model, _ = planted(tier)  # this tier's assistant, fine-tuned for 6,000 steps (cached)
    size = sum(p.numel() for p in model.parameters())
    print(f"{tier:5} assistant planted: {size:,} parameters")
