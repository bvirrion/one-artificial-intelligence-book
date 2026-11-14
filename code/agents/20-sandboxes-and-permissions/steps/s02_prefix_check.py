import os

from workspace import WS, make, try_reads


def read_file(rel):
    """Read a file of the workspace: the path must start with the workspace's own."""
    path = os.path.join(WS, rel)
    if not path.startswith(str(WS)):
        raise PermissionError("outside the workspace")
    with open(path) as f:
        return f.read()


make()
print("a check on the joined path's prefix:")
try_reads(read_file)
