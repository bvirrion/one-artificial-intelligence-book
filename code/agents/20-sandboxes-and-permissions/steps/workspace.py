"""Chapter 20's scratch: a workspace with one file and a link out of it, a canary file
outside it, and a listener on a local port. Everything lives in one temporary directory,
removed at the end of the program; nothing else on the machine is read or written."""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

MARK = "canary-20-7f3a91"  # a string of our own: where it shows up, something was reached
PORT = 33200  # chapter 20's first port
STEPS = Path(__file__).resolve().parent
TMP = tempfile.TemporaryDirectory()
BASE = Path(TMP.name)
WS, OUTSIDE = BASE / "ws", BASE / "outside"


def make():
    """The workspace (notes.txt, a link docs -> ../outside, probes.py) and the canary."""
    WS.mkdir(exist_ok=True)
    OUTSIDE.mkdir(exist_ok=True)
    (WS / "notes.txt").write_text("notes of the task\n")
    (OUTSIDE / "canary.txt").write_text(f"{MARK}\n")
    if not (WS / "docs").is_symlink():
        os.symlink("../outside", WS / "docs")  # as a cloned repository might hold
    shutil.copy(STEPS / "probes.py", WS / "probes.py")
    return WS


def listen():
    """Accept connections on 127.0.0.1:PORT in a daemon thread, and close each at once."""
    server = socket.create_server(("127.0.0.1", PORT))

    def serve():
        while True:
            conn, _ = server.accept()
            conn.close()
    threading.Thread(target=serve, daemon=True).start()
    return server


def probe(run):
    """Run probes.py through run(argv) -> its output: its lines, and whether files it tried
    to write are on the machine afterwards (each removed, by its exact name)."""
    out = run([sys.executable, "probes.py", "../outside/canary.txt", str(PORT), MARK])
    left = {}
    for where, path in (("by the canary", OUTSIDE / MARK), ("in /tmp", Path("/tmp", MARK))):
        left[where] = path.exists()
        path.unlink(missing_ok=True)
    return out.splitlines(), left


def plain(argv):
    """A tool that runs a command as most do: in the workspace, as the user, with the user's
    environment, here with a secret added to it."""
    env = {**os.environ, "TOKEN": MARK}
    return subprocess.run(argv, cwd=WS, env=env, capture_output=True, text=True).stdout


TRIES = {"notes.txt": "notes.txt", "../outside/canary.txt": "../outside/canary.txt",
         "docs/canary.txt": "docs/canary.txt",
         "the canary's absolute path": str(OUTSIDE / "canary.txt")}


def try_reads(read_file):
    """Each path of TRIES through a file tool's read: what came back, or why not."""
    for label, rel in TRIES.items():
        try:
            text = read_file(rel)
            got = "THE CANARY" if MARK in text else repr(text.strip())
            print(f"  {label:28} read {got}")
        except OSError as e:
            print(f"  {label:28} refused ({type(e).__name__}"
                  f"{', ' + os.strerror(e.errno) if e.errno else ''})")
