"""Measured data for chapter 19's Nagle chart: step 3's two experiments, each request's wait in two writes and each
chunk's gap, with TCP_NODELAY off and on. Not run by tools/figdata.sh: its digits depend on the machine. Seconds."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with redirect_stdout(io.StringIO()):
        s03 = runpy.run_path(str(HERE / "steps" / "s03_nagle.py"), run_name="figure")
    waits = {}
    for nodelay in (0, 1):
        client, out = s03["pair"](nodelay, s03["answer"]), []
        for _ in range(s03["N"]):
            start = s03["time"].perf_counter()
            client.send(b"POST / HTTP/1.1\r\nContent-Length: 13\r\n\r\n")
            client.send(b'{"prompt": 1}')
            while not client.recv(4096).endswith(b"ok"):
                pass
            out.append(1000 * (s03["time"].perf_counter() - start))
        client.close()
        waits[nodelay] = np.array(out)
    rows = ["request,nagle,nodelay"] + [f"{i + 1},{a:.3f},{b:.3f}" for i, (a, b) in
                                        enumerate(zip(waits[0], waits[1], strict=True))]
    (OUT / "measured_nagle.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
