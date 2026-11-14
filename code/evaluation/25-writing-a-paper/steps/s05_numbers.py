
from evidence import DRAFTS, flat
from numcheck import numbers

values = flat()
for name in ("draft_two", "draft_one"):
    found = numbers((DRAFTS / f"{name}.tex").read_text(), values)
    alone = [n for n in found if len(n.keys) == 1]
    print(f"{name}.tex: {len(found)} numbers, {sum(1 for n in found if n.keys)} with a "
          f"source, {len(alone)} of them with exactly one")
    for n in found[:4] + [n for n in found if not n.keys]:
        where = n.keys[0] + (f" and {len(n.keys) - 1} more" if len(n.keys) > 1 else "") \
            if n.keys else "NO SOURCE in the results files"
        print(f"  line {n.line:2}  {n.text + ('%' if n.percent else ''):<8} {where}")
