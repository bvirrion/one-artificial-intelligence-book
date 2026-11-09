"""Exercise 7: what torch.distributed.checkpoint's .metadata records for one weight, against our manifest."""
import ast
import tempfile
from pathlib import Path

from torch.distributed.checkpoint import FileSystemReader

KEY = "model.head.weight"


def s08():
    tree = ast.parse((Path(__file__).parents[1] / "steps" / "s08_library.py").read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if not isinstance(n, ast.With)]
    space = {"__name__": "s08"}
    exec(compile(tree, "s08_library.py", "exec"), space)
    space["PORT"] = 29739
    return space


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        s08()["run"](4, 10, save_to=root)
        metadata = FileSystemReader(root).read_metadata()
        entry = metadata.state_dict_metadata[KEY]
        print(f"{KEY}: global size {tuple(entry.size)}, {entry.properties.dtype}, {len(entry.chunks)} chunks")
        for chunk in entry.chunks:
            where = next(info for index, info in metadata.storage_data.items()
                         if index.fqn == KEY and tuple(index.offset) == tuple(chunk.offsets))
            print(f"  offsets {tuple(chunk.offsets)}, sizes {tuple(chunk.sizes)}: file {where.relative_path}, "
                  f"bytes {where.offset:,} to {where.offset + where.length:,}")
        others = sorted({type(m).__name__ for m in metadata.state_dict_metadata.values()})
        print(f"{len(metadata.state_dict_metadata)} entries in all, of kinds {others}")
