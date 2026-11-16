"""The transformer trained from scratch on the demonstrations alone (cached), then tested on
20 new scenes of each seen pair."""
import rollout
import vla

model = vla.trained(pretrain=False)
r = model.report
print(f"{r['parameters']:,} parameters, {r['settings']['steps']:,} steps of 64 decisions "
      f"from {r['decisions']:,}; final loss {r['loss']:.3f}")
runs = rollout.episodes(model, vla.SEEN)
print(f"seen pairs: {rollout.rate(runs):.0%} of 240 new scenes succeed")
print("blocks moved:", sum(r.moved_most[0] != "none" for r in runs), "of 240 scenes")
