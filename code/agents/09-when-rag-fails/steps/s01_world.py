from lab.reader import answer, fact_world, load

world = fact_world(seed=0)  # invented: 300 towns, four facts each, none of them true
print(f"{len(world)} facts about {len(world) // 4} towns; the first town:")
for fact in world[:4]:
    print("  ", fact.passage())
model, report = load()  # trained once: about a quarter of an hour on one core
print(f"READER: {sum(p.numel() for p in model.parameters()):,} parameters, "
      f"{report['steps']} steps, {report['seconds']} s")
print("loss:", " ".join(f"{x:.2f}" for x in report["curve"][::4]))
passages = [world[5].passage(), world[0].passage(), world[9].passage()]
reply = answer(model, world[0].question(), passages)
print(world[0].question(), "->", reply)
