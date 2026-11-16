"""One process against two: the largest weight difference after 1, 5 and 20 steps."""
import socket
import subprocess
import sys

import _path  # noqa: F401
import s07_ddp
import torch
from lab.runcache import cache_dir

STEPS = int(sys.argv[2]) if sys.argv[1:2] == ["--steps"] else None
if STEPS is None:
    for steps in (1, 5, 20):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = str(s.getsockname()[1])
        ranks = [subprocess.Popen([sys.executable, __file__, "--steps", str(steps), r, port])
                 for r in "01"]
        assert all(p.wait() == 0 for p in ranks)
        s07_ddp.STEPS = steps
        two, one = s07_ddp.network(), s07_ddp.run()
        two.load_state_dict(torch.load(cache_dir() / "gi25-ddp-steps.pt"))
        gap = max(float((a - b).abs().max()) for a, b in
                  zip(two.state_dict().values(), one.state_dict().values(), strict=True))
        print(f"after {steps:2} steps: largest difference {gap:.1e}")
else:
    s07_ddp.STEPS = STEPS
    model = s07_ddp.run(int(sys.argv[3]), 2, int(sys.argv[4]))
    if sys.argv[3] == "0":
        torch.save(model.state_dict(), cache_dir() / "gi25-ddp-steps.pt")
