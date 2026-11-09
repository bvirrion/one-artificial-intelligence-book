"""A new file: a helper that every distributed test goes through. It gives each rank a socket timeout, waits with a
deadline, and on the way out kills every process still alive and checks by pid that none is left."""
import contextlib
import os
import time

from s05_multi import start


@contextlib.contextmanager
def ranks(world, port, stall=False, socket_timeout=2.0):
    procs = start(world, port, stall=stall, timeout=str(socket_timeout))
    try:
        yield procs
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.communicate()
        for p in procs:
            with contextlib.suppress(ProcessLookupError):
                os.kill(p.pid, 0)
                raise AssertionError(f"rank pid {p.pid} is still alive")


def outcome(procs, deadline):
    began = time.monotonic()
    for p in procs:
        p.wait(timeout=max(0.1, deadline - (time.monotonic() - began)))
    return [p.returncode for p in procs], time.monotonic() - began


if __name__ == "__main__":
    with ranks(4, 29962) as procs:
        codes, seconds = outcome(procs, deadline=60)
        print(f"healthy: exit codes {codes}")
    with ranks(4, 29963, stall=True) as procs:
        try:
            outcome(procs[:3], deadline=20)
        finally:
            codes = [p.poll() for p in procs]
            print(f"rank 3 stalls: exit codes of ranks 0-2 {codes[:3]}, rank 3 {codes[3] or 'alive'}")
            print("rank 0 says:", procs[0].stderr.read().strip().splitlines()[-1])
    print("processes left:", [p.pid for p in procs if p.poll() is None])
