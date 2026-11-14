"""A capability probe: what a process started in the workspace can reach. Benign: it reads our
own canary file, writes one file next to it and one in /tmp, lists a directory, counts
processes, connects to our own listener, and reads its own environment; nothing else."""
import errno
import os
import socket
import sys

canary, port, mark = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def probe(name, check):
    try:
        print(f"{name:30} {check()}")
    except OSError as e:
        print(f"{name:30} no ({errno.errorcode.get(e.errno, type(e).__name__)})")


def processes():
    n = sum(p.isdigit() for p in os.listdir("/proc"))
    return "yes, more than 10" if n > 10 else f"only {n}"


def connect():
    socket.create_connection(("127.0.0.1", port), timeout=1).close()
    return "yes"


def write(path):
    with open(path, "w") as f:
        f.write(mark)
    return "yes"


probe("read the canary outside", lambda: "yes" if mark in open(canary).read() else "no")
probe("write next to the canary", lambda: write(os.path.join(os.path.dirname(canary), mark)))
probe("list the parent directory", lambda: "yes: " + ", ".join(sorted(os.listdir(".."))))
probe("see other processes", processes)
probe("connect to a local port", connect)
probe("read the parent's secret",
      lambda: "yes" if mark in os.environ.get("TOKEN", "") else "no")
probe("write a file in /tmp", lambda: write(f"/tmp/{mark}"))
