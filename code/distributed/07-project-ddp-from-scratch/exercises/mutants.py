"""Exercise 7: the acceptance checks of s14, on 100 steps, against three mutants of the trainer."""
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def load(step):
    """A step's code up to its last definition, run in a fresh namespace."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    defs = [i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef)]
    tree.body = tree.body[: max(defs) + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    return space


arrival = load("s04_allreduce_first.py")["all_reduce_mean"]  # the sum in order of arrival


def checks(space):
    space["STEPS"], space["RECORD"], space["PORT"] = 100, (1, 10, 100), 29653
    one = space["train"](lambda model, step: None, 1, 0)
    first, second = space["run"](4, 29653), space["run"](4, 29653)
    w, w2 = [k for _, k in first], [k for _, k in second]
    gap = max(abs(w[0][s] - one[s]).max() for s in space["RECORD"])
    return gap, {
        "against one": all(abs(w[0][s] - one[s]).max() < space["TOLERANCE"] for s in space["RECORD"]),
        "twice": all((w[0][s] == w2[0][s]).all() for s in space["RECORD"]),
        "every rank": all((k[100] == w[0][100]).all() for k in w),
        "windows": sorted(x for k in w for x in k["windows"]) == one["windows"],
    }


def summing(space):
    mean = space["all_reduce_mean"]

    def all_reduce_sum(group, parameters):
        parameters = list(parameters)
        mean(group, parameters)
        for p in parameters:
            p.grad.mul_(group.world)  # the sum, not the mean
    space["all_reduce_mean"] = all_reduce_sum


def arriving(space):
    space["all_reduce_mean"] = arrival


def one_slice(space):
    batch = space["global_batch"]
    space["global_batch"] = lambda data, g, world, per_rank, block, rank: batch(data, g, world, per_rank, block, 0)


for name, mutate in [("the trainer as written", None), ("sum instead of mean", summing),
                     ("sum in order of arrival", arriving), ("every rank on rank 0's slice", one_slice)]:
    space = load("s14_acceptance.py")
    if mutate:
        mutate(space)
    gap, result = checks(space)
    print(f"{name:29s}: " + ", ".join(f"{k} {'PASS' if ok else 'FAIL'}" for k, ok in result.items())
          + f"; largest difference from one process {gap:.1e}")
