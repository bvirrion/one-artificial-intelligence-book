"""Temporal ensembling: query the chunked policy at every decision and execute, for each
decision, the weighted mean of every chunk that covers it, oldest weighted most."""
from policies import trained
from rollout import evaluate, switches

policy = trained("diffusion", horizon=8, steps=6000)
for ensemble in (False, True):
    run = evaluate(policy, range(1000, 1050), execute=1, ensemble=ensemble)
    print(f"execute 1 of 8, {'ensembled' if ensemble else 'latest chunk'}: success "
          f"{run.success.mean():.0%}, hit {run.hit.mean():.0%}, "
          f"switches per episode {switches(run.actions).mean():.2f}")
