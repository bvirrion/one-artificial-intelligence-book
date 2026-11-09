import tracemalloc

tracemalloc.start()
before = tracemalloc.get_traced_memory()[0]
parent = {(r, c): (r, c - 1) for r in range(1000) for c in range(100)}
per_node = (tracemalloc.get_traced_memory()[0] - before) / len(parent)
tracemalloc.stop()
print(f"one stored state costs about {per_node:.0f} bytes in a Python dictionary")

print("b   d  nodes up to depth d  memory")
for b in (2, 4, 10):
    for d in (10, 20):
        nodes = (b ** (d + 1) - 1) // (b - 1)
        print(f"{b:2d} {d:3d} {nodes:20.3g}  {nodes * per_node / 1e9:9.3g} GB")

nodes, d = 1, 0
while (nodes + 4 ** (d + 1)) * per_node <= 1e9:
    d += 1
    nodes += 4**d
print(f"1 GB holds every state down to depth {d} at b = 4")
