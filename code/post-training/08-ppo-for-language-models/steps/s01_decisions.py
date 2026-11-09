from lab.pocket import PocketTokenizer, sft_model
from lab.rollouts import sample_rollouts

tok = PocketTokenizer()
policy = sft_model(seed=2)  # ch. 6's supervised pocket model, cached
ro = sample_rollouts(policy, [tok.encode("3+4=?")], 12, stop=tok.stop, seed=1,
                     forbid=[tok.pad])
print(f"prompt ids {ro.prompts[0].tolist()}; {ro.actions.shape[1]} decisions, "
      f"{ro.lengths[0].item()} in the mask")
print(" t  state           action   log-prob  mask")
for t, (a, lp,
        m) in enumerate(zip(ro.actions[0].tolist(), ro.logp[0].tolist(), ro.mask[0].tolist(),
                            strict=True)):
    state = "3+4=?" + tok.decode(ro.actions[0, :t].tolist())
    action = "<stop>" if a == tok.stop else repr(tok.chars[a])
    print(f"{t:2d}  {state!r:<14}  {action:<7}  {lp:8.3f}  {m}")
print(f"log-probability of the reply: {(ro.logp * ro.mask).sum().item():.3f}")
