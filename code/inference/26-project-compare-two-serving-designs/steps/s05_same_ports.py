"""Both designs at once, to halve the wait: design B's engine started on design A's ports.
Then the check that the driver makes before every run from now on."""
import os
import runpy
import socket

from lab.engine_ctl import Engine, ask

D = runpy.run_path("steps/s04_design_b.py")


def free(port):
    """True if nothing listens on the port: a bind succeeds."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # closed runs do not count
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def run(design, trace=D["T"]["TRACE"], where=None, **kw):
    """The driver's run, refused while anything holds one of the design's four ports."""
    taken = [p + k for p in D["PORTS"][design] for k in (0, 1) if not free(p + k)]
    if taken:
        raise RuntimeError(f"design {design}: ports {taken} are taken; another run?")
    return D["run"](design, trace, where, **kw)


if __name__ == "__main__":
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # the children's messages; codes follow
    a0, a1 = D["PORTS"]["A"]
    with Engine(port=a0) as e0, Engine(port=a1) as e1:
        with Engine(port=a0) as b0:  # design B's first engine, with A's numbers by mistake
            print(f"B's engine started: its stats answer, model {b0.stats()['model']}")
            codes = [p.wait(timeout=10) for p in b0.procs]
            print(f"B's own worker and router had exited, codes {codes}; A's answered")
        for e in (e0, e1):
            word = ask(e.port, "stats\n").split()[0]
            print(f"A's engine on {e.port}: answers {word!r}")
        try:
            run("A")
        except RuntimeError as err:
            print(f"the check: {err}")
