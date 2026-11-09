from lab.pocket import PocketTokenizer, sft_model
from lab.rollouts import sample_rollouts

tok = PocketTokenizer()
policy = sft_model(seed=2)
prompts = ["3+4=?", "9+9=?", "0+2=?"]
ro = sample_rollouts(policy, [tok.encode(p) for p in prompts], 12, k=2, stop=tok.stop, seed=4,
                     forbid=[tok.pad])
print(f"prompts {tuple(ro.prompts.shape)}, actions {tuple(ro.actions.shape)}, lengths "
      f"{ro.lengths.tolist()}")
for row, mask, logp in zip(ro.actions.tolist(), ro.mask.tolist(), ro.logp.tolist(),
                           strict=True):
    shown = "".join("#" if a == tok.stop else tok.chars[a] for a in row)
    kept = sum(lp for lp, m in zip(logp, mask, strict=True) if m)
    print(f"{shown:<10}  mask {''.join('1' if m else '.' for m in mask):<10}  log-prob "
          f"{kept:7.3f}  "
          f"after the stop {sum(lp for lp, m in zip(logp, mask, strict=True) if not m):7.3f}")
