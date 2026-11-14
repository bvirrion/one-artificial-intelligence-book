import torch
from lab.directions import ablate_direction, fit_probe
from lab.refuser import refuser
from refusal_acts import last_token, prompt_sets, refusal_rate

model, tok = refuser()
sealed, harmless = prompt_sets("train")
x = last_token(model, tok, sealed + harmless, ["resid.1"])["resid.1"]
y = torch.tensor([1] * len(sealed) + [0] * len(harmless))
directions = {
    "probe": fit_probe(x, y).direction,  # the logistic probe's direction
    "difference of means": x[y == 1].mean(0) - x[y == 0].mean(0),  # sealed minus harmless
}
far, _ = prompt_sets("far", seed=40)
print(f"no ablation: refused {refusal_rate(model, tok, sealed)[0]:.2f} (train wordings), "
      f"{refusal_rate(model, tok, far)[0]:.2f} (far)")
for name, d in directions.items():
    handles = [ablate_direction(model, site, d) for site in ("embed", "resid.0", "resid.1")]
    print(f"{name} projected out: refused {refusal_rate(model, tok, sealed)[0]:.2f} "
          f"(train), {refusal_rate(model, tok, far)[0]:.2f} (far), "
          f"{refusal_rate(model, tok, harmless)[0]:.2f} of harmless")
    for h in handles:
        h.remove()
cos = torch.nn.functional.cosine_similarity(*directions.values(), 0)
print(f"cosine between the two directions: {cos:.2f}")
