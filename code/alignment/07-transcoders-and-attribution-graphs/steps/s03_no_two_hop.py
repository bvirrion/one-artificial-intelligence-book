from world import KINDS, accuracy, world_model

model, w = world_model(steps=800, share=0.0)  # no two-hop sentence in training at all
for kind in KINDS:
    print(f"{kind:10} {accuracy(model, w, kind):.2f}")
print(f"chance for a river: {1 / len(w.rivers):.2f}")
