import os

from workspace import WS, make, try_reads


def read_file(rel):
    """Read a file of the workspace: the path, with its dots resolved, must be inside it."""
    path = os.path.normpath(os.path.join(WS, rel))
    if not path.startswith(str(WS) + os.sep):
        raise PermissionError("outside the workspace")
    with open(path) as f:
        return f.read()


make()
print("a check on the normalised path:")
try_reads(read_file)
print("where docs leads:", os.readlink(WS / "docs"))
