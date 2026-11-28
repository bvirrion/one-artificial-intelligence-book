"""s09's block compiled with dynamic shapes off, on the same 12 lengths:
one graph per length, until the recompile limit. Past it, each new length runs the
Python as written, eagerly, after one warning. A backend that counts shows which
calls ran a graph."""
import torch
import torch._dynamo as dynamo
from graphs import WARNINGS, block

ran = []


def counting(gm, example_inputs):           # a backend: gets each graph dynamo builds
    def run(*args):
        ran.append(True)
        return gm.forward(*args)
    return run


print("recompile limit:", dynamo.config.recompile_limit)
compiled = torch.compile(block(), backend=counting, dynamic=False)
with torch.no_grad():
    for T in range(16, 112, 8):
        before = len(ran)
        compiled(torch.randn(8, T, 128))
        compiled(torch.randn(8, T, 128))           # a second call at the same length
        print(f"T {T:3d}: {'ran a graph' if len(ran) > before else 'ran eagerly'}")
    before = len(ran)
    compiled(torch.randn(8, 16, 128))              # a length that has its graph
    print(f"T  16 again: {'ran a graph' if len(ran) > before else 'ran eagerly'}")
print(f"{len(WARNINGS)} warning: {WARNINGS[0].splitlines()[0]}")
