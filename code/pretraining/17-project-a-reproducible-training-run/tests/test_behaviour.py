"""What the chapter claims about its acceptance checks, on small hand-made run directories: CI checks this."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


NS = defs("s01_goal.py", "read", "NEEDED", "manifest_complete", "log_complete", "resumed_where_predicted",
          "same_weights")


def write(run, name, value):
    (run / name).write_text(json.dumps(value), encoding="utf8")


def test_the_log_check_wants_one_line_per_update_in_order(tmp_path):
    write(tmp_path, "manifest.json", {"config": {"steps": 4}})
    lines = [{"step": s, "loss": 1.0} for s in (0, 1, 2, 3)]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf8")
    assert NS["log_complete"](tmp_path) == ""
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines[:1] + lines[2:]),
                                        encoding="utf8")
    assert NS["log_complete"](tmp_path) == "3 lines for 4 updates, 1 missing"


def test_the_resume_check_predicts_the_last_checkpoint_before_each_kill(tmp_path):
    write(tmp_path, "manifest.json", {"config": {"checkpoint_every": 500}})
    write(tmp_path, "result.json", {"resumed_at": [500, 1000]})
    assert NS["resumed_where_predicted"](tmp_path, [700, 1300]) == ""
    write(tmp_path, "result.json", {"resumed_at": []})  # a run that started again from zero
    assert NS["resumed_where_predicted"](tmp_path, [700, 1300]) == "resumed at [], predicted [500, 1000]"


def test_the_manifest_check_names_what_is_missing(tmp_path):
    write(tmp_path, "manifest.json", {k: 0 for k in NS["NEEDED"] if k not in ("env", "kernels")})
    assert NS["manifest_complete"](tmp_path) == "no kernels, env"


def test_the_weights_check_compares_fingerprints(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write(tmp_path / "a", "result.json", {"digest": "75bf3d89467a"})
    write(tmp_path / "b", "result.json", {"digest": "4405cd449bf9"})
    assert NS["same_weights"](tmp_path / "a", tmp_path / "a") == ""
    assert NS["same_weights"](tmp_path / "a", tmp_path / "b") == "fingerprints 75bf3d89467a and 4405cd449bf9"
