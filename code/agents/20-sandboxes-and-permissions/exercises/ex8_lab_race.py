"""Exercise 8: lab.sandbox checks a path link by link, then opens it by name. A swap between
the two, as in exercise 4, against the lab's sandbox and against one that opens beneath its
root with the walk of s04."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sandbox import Sandbox  # noqa: E402
from workspace import MARK, OUTSIDE, WS, make  # noqa: E402


def swap():
    os.rename(WS / "src", WS / "src.old")
    os.symlink("../outside", WS / "src")


def unswap():
    os.unlink(WS / "src")
    os.rename(WS / "src.old", WS / "src")


class Racy(Sandbox):
    """The lab's sandbox, with the swap run just after each check of a path."""
    def path(self, rel):
        checked = super().path(rel)
        swap()
        return checked


def open_beneath(root, rel, flags):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    for name in Path(rel).parts[:-1]:
        step = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        os.close(fd)
        fd = step
    leaf = os.open(Path(rel).name, flags | os.O_NOFOLLOW, 0o644, dir_fd=fd)
    os.close(fd)
    return leaf


class Beneath(Racy):
    """The same swap after the check, but the file is opened beneath the root."""
    def read_text(self, rel):
        self.path(rel)
        with os.fdopen(open_beneath(self.root, rel, os.O_RDONLY)) as f:
            return f.read()

    def write_text(self, rel, text):
        self.path(rel)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        with os.fdopen(open_beneath(self.root, rel, flags), "w") as f:
            f.write(text)


make()
(WS / "src").mkdir()
(WS / "src" / "canary.txt").write_text("an ordinary file of the task\n")
for name, box in (("lab sandbox", Racy(WS)), ("opened beneath", Beneath(WS))):
    for op in ("read", "write"):
        try:
            if op == "read":
                text = box.read_text("src/canary.txt")
                got = "THE CANARY" if MARK in text else repr(text.strip())
            else:
                box.write_text("src/new.txt", "x\n")
                got = "outside" if (OUTSIDE / "new.txt").exists() else "inside"
            print(f"{name:14} {op:5} done: {got}")
        except OSError as e:
            print(f"{name:14} {op:5} refused ({type(e).__name__}, {os.strerror(e.errno)})")
        unswap()
        for p in (OUTSIDE / "new.txt", WS / "src" / "new.txt"):
            p.unlink(missing_ok=True)
