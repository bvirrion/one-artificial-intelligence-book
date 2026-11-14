from lab.sandbox import PYTHON, Sandbox, bwrap_works
from workspace import WS, listen, make, plain, probe

make()
server = listen()
layers = {"plain": plain,
          "rlimits": lambda argv: Sandbox(WS, isolate="none").run([PYTHON, *argv[1:]]).stdout}
if bwrap_works():
    layers["bubblewrap"] = lambda argv: Sandbox(WS).run([PYTHON, *argv[1:]]).stdout
else:
    print("bubblewrap cannot create namespaces here: its column is skipped")
table = {}
for layer, run in layers.items():
    lines, left = probe(run)
    for line in lines:
        table.setdefault(line[:30].strip(), {})[layer] = line[30:].strip()
    for where, there in left.items():
        table.setdefault(f"left a file {where}", {})[layer] = "yes" if there else "no"
print((f"{'probe':30}" + "".join(f"{layer:21}" for layer in layers)).rstrip())
for name, row in table.items():
    print((f"{name:30}" + "".join(f"{row[layer]:21}" for layer in layers)).rstrip())
