"""Fresh copies of the toy repository, each with its planted bugs, in one temporary directory
that is removed when the program ends."""
import itertools
import tempfile
from pathlib import Path

from lab.sandbox import Sandbox
from lab.toyrepo import make_repo

TMP = tempfile.TemporaryDirectory()
COUNT = itertools.count(1)


def fresh(*bugs):
    """(Repo, Sandbox) of a new copy with the given bugs (ids of lab.toyrepo.BUGS)."""
    root = Path(TMP.name) / f"repo{next(COUNT)}"
    return make_repo(root, bugs), Sandbox(root)
