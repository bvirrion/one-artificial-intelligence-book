"""One sequence for the transformer: 16 patches of the picture, the 5 words, a state token and
3 query tokens, one per axis of the action."""
import torch
import vla

d = vla.demos()
model = vla.VLA()
images = torch.as_tensor(d["images"][:1])
patches = images.float().unfold(2, 8, 8).unfold(3, 8, 8)
print(f"picture {tuple(images.shape[1:])} -> patches {tuple(patches.shape[2:4])} of "
      f"{tuple(patches.shape[1:2]) + tuple(patches.shape[4:])} = 16 tokens of 192 numbers")
f = model.features(images, torch.as_tensor(d["states"][:1]),
                   torch.as_tensor(d["words"][:1]), torch.as_tensor(d["arm"][:1]))
print(f"sequence of {len(model.position)} tokens of width {model.position.shape[1]}: "
      "16 patches, 5 words, 1 state, 3 queries")
print(f"the queries' outputs: {tuple(f.shape)}; logits per axis: {model.out.out_features}")
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
