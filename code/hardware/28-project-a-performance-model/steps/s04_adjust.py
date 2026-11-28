"""Set the two free parameters on the development set, and nothing else: the f and o that
minimise the root mean square of the log errors, then each development point's error."""
from acceptance import fit
from points import dev
from throughput import error

f, o = fit(dev)
print(f"fitted on {len(dev)} development points: f = {f:.2f}, o = {o:.1f}")
for x in dev:
    print(f"  {x.name:5} {error(x, f, o):+6.1%}")
print(f"o = 0.9 instead: {', '.join(f'{error(x, f, 0.9):+.1%}' for x in dev)}")
