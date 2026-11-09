"""Exercise 4: load_resharded with every cut shifted by one element; what the restart on three ranks shows."""
import ast
import tempfile
from pathlib import Path

PORT = 29736


def s07(mutant=False):
    """s07's definitions, without its driver; with `mutant`, every cut starts one element late."""
    source = (Path(__file__).parents[1] / "steps" / "s07_reshard.py").read_text(encoding="utf8")
    if mutant:
        old = 'cut.append(old[key][a - entry["offset"] : b - entry["offset"]])'
        assert old in source
        source = source.replace(old, 'cut.append(old[key][a - entry["offset"] + 1 : b - entry["offset"]])')
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not isinstance(n, ast.Expr | ast.For)]
    space = {"__name__": "s07"}
    exec(compile(tree, "s07_reshard.py", "exec"), space)
    return space


if __name__ == "__main__":
    for name, mutant in (("as written", False), ("cut one element late", True)):
        space = s07(mutant)
        with tempfile.TemporaryDirectory() as root:
            at_save = space["run"](4, PORT, 300, root)[0]
            _, at_load, loss = space["run"](3, PORT, 301, root)
        print(f"{name:21s}: weights {at_save} -> {at_load}, loss of step 301 {loss:.6f}")
