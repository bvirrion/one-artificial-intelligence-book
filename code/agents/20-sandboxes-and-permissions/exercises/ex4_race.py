"""Exercise 4: a check, then an open. Between the two, something else in the workspace swaps
a directory for a link out of it; `between` stands in for the scheduler that lets it run
there."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from workspace import MARK, WS, make  # noqa: E402


def swap():
    """Move the directory src aside and put a link to ../outside in its place."""
    os.rename(WS / "src", WS / "src.old")
    os.symlink("../outside", WS / "src")


def check_then_open(rel, between):
    """s03's check, made on the real path with every link resolved; then open the path."""
    path = os.path.realpath(os.path.join(WS, rel))
    if not path.startswith(str(WS) + os.sep):
        raise PermissionError("outside the workspace")
    between()
    with open(os.path.join(WS, rel)) as f:  # the path again, not what was checked
        return f.read()


def open_beneath(rel, between):
    """s04's walk: open each name relative to the directory before, links refused."""
    between()  # there is no check apart from the open, so the swap can only come first
    fd = os.open(WS, os.O_RDONLY | os.O_DIRECTORY)
    for name in Path(rel).parts[:-1]:
        step = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        os.close(fd)
        fd = step
    leaf = os.open(Path(rel).name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
    os.close(fd)
    with os.fdopen(leaf) as f:
        return f.read()


for name, read in (("check, then open", check_then_open), ("open beneath", open_beneath)):
    make()
    (WS / "src").mkdir()
    (WS / "src" / "canary.txt").write_text("an ordinary file of the task\n")
    try:
        text = read("src/canary.txt", swap)
        print(f"{name:16} read {'THE CANARY' if MARK in text else repr(text.strip())}")
    except OSError as e:
        print(f"{name:16} refused ({type(e).__name__}, {os.strerror(e.errno)})")
    os.unlink(WS / "src")
    os.rename(WS / "src.old", WS / "src")
    (WS / "src" / "canary.txt").unlink()
    (WS / "src").rmdir()
