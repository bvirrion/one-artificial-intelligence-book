import os
from pathlib import Path

from lab.sandbox import Sandbox
from workspace import WS, make, try_reads


def read_file(rel):
    """Open the file one name at a time, each relative to the directory before it, from the
    workspace down; refuse absolute paths, '..' and any symbolic link on the way."""
    parts = Path(rel).parts
    if Path(rel).is_absolute() or ".." in parts:
        raise PermissionError("outside the workspace")
    fd = os.open(WS, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in parts[:-1]:
            step = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = step
        leaf = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
    finally:
        os.close(fd)
    with os.fdopen(leaf) as f:
        return f.read()


make()
print("open beneath the workspace, no links followed:")
try_reads(read_file)
print("lab.sandbox's check, link by link on the path:")
try_reads(Sandbox(WS).read_text)
