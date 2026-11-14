import textwrap
import traceback

from lab.coder import EditError, replace_edit
from repos import fresh


def naive_edit(sb, path, old, new):  # the first applier: find the text, splice in the new
    text = sb.read_text(path)
    i = text.index(old)
    sb.write_text(path, text[:i] + new + text[i + len(old):])


# Three edits of the discount line, written by hand to try the appliers: with its spacing
# tidied, too short to say which line it means, and as the file has it.
EDITS = [("total_cents*(100 + percent)//100", "total_cents*(100 - percent)//100"),
         ("return total", "return total_cents"),
         ("(100 + percent) // 100", "(100 - percent) // 100")]
repo, sb = fresh("pricing_discount_sign")
try:
    naive_edit(sb, "shop/pricing.py", *EDITS[0])
except ValueError as e:
    where = traceback.extract_tb(e.__traceback__)[-1]
    print(f"the loop died: ValueError: {e} (line {where.lineno}, in {where.name})")

for old, new in EDITS:
    try:
        out = f"applied: {replace_edit(sb, 'shop/pricing.py', old, new)}"
    except EditError as e:
        out = f"EditError: {e}"
    print(textwrap.fill(out, 88, initial_indent=f"{old!r} -> ", subsequent_indent="    "))
