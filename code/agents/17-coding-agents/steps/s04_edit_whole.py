from fixes import a_fix
from lab.agent import count_tokens
from lab.coder import whole_edit
from lab.toyrepo import BUGS, run_tests
from repos import fresh


def retyped(bug, seed, slip=0.02):
    """The stand-in's fix written back as the whole file, each unchanged line dropped with
    chance slip: the lines lost, and the visible tests after."""
    repo, sb = fresh(bug)
    proposer, patch = a_fix(repo, sb, seed)
    if patch is None:
        return None
    whole = proposer.rewrite(sb.read_text(patch.path), patch, slip)
    changes = whole_edit(sb, patch.path, whole)
    kept = patch.old.split("\n")
    lost = [c[1:].strip() for c in changes if c[0] == "-" and c[1:] not in kept]
    return patch, whole, [x for x in lost if x], run_tests(sb)


patch, whole, _, _ = retyped("pricing_discount_sign", 0)
print(f"one fix, pricing.py: the changed line, old and new, {patch.tokens} tokens; "
      f"the whole file, {count_tokens(whole)}")
for seed in range(8):
    _, _, lost, report = retyped("pricing_discount_sign", seed)
    print(f"  seed {seed}: lines lost {lost}; visible tests failing {len(report.failed)}"
          + "".join(f"\n    {t.rsplit('.', 1)[1]}: {m}" for t, m in report.failed))

runs = [r for r in (retyped(b.id, 0) for b in BUGS) if r]
print(f"\n{len(runs)} fixes written whole at slip 0.02: {sum(bool(r[2]) for r in runs)} lose "
      f"a line, {sum(not r[3].green for r in runs)} leave a visible test failing")
