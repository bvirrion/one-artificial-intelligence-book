"""Two GPUs in one server, and two in different servers, moving 1 GB on servers.py's
published rates: the path netsim takes, its slowest link, and the time; then the second
path costed at NVLink speed, as if it never left the server."""
import textwrap

from lab.netsim import GB, Flow, simulate
from servers import NVLINK, describe, two_servers

net = two_servers()
for src, dst in (("gpu0A", "gpu1A"), ("gpu0A", "gpu0B")):
    r = simulate(net, [Flow(src, dst, 1 * GB)])
    print(textwrap.fill(f"{src} to {dst}: {1e3 * r.time:.2f} ms; "
                        f"{describe(net, r.paths['f0'])}", 84, subsequent_indent="    "))
cross = simulate(net, [Flow("gpu0A", "gpu0B", 1 * GB)]).time
print(f"costed at NVLink speed: {1e3 * GB / NVLINK:.2f} ms, "
      f"{cross / (GB / NVLINK):.0f} times too fast")
