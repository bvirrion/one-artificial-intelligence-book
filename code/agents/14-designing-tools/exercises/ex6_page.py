"""Exercise 6: page sizes for list_orders: the tokens of one page, and of reading every page."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import contextlib  # noqa: E402
import io  # noqa: E402

from lab.agent import count_tokens  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from s08_size import list_page  # noqa: E402

for limit in (5, 20, 50, 100, 400):
    first = list_page({"status": "pending"}, limit)
    pages, total, after = 0, 0, 0
    while True:
        page = list_page({"status": "pending", "after": after}, limit)
        pages, total = pages + 1, total + count_tokens(page)
        if after + limit >= 384:
            break
        after += limit
    print(f"page of {limit:3}: first page {count_tokens(first):6,} tokens; all {pages:3} pages "
          f"{total:7,} tokens")
