from world import world_model

model, w = world_model(steps=800)
print("step   loss   born  river  two-hop seen  two-hop held out")
for step, loss, born, river, seen, held in model.log:  # every 100 steps
    print(f"{step:4d}  {loss:.3f}  {born:.2f}   {river:.2f}  {seen:12.2f}  {held:16.2f}")
