from lab.transcoder import transcoder_report
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders(m=128, k=8)  # one per block: 128 features, 8 on at a time
r = transcoder_report(model, tcs, w.stream(seed=5))  # sentences drawn afresh
for b in tcs:
    print(f"block {b}: FVU {r['fvu'][b]:.4f}  L0 {r['l0'][b]:.1f}  dead {r['dead'][b]:.3f}")
print(f"loss: clean {r['loss_clean']:.3f}, both layers replaced {r['loss_replaced']:.3f}, "
      f"both mean-ablated {r['loss_ablated']:.3f}")
print(f"loss recovered {r['loss_recovered']:.4f}")
