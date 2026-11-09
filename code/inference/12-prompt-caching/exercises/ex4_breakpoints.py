"""Exercise 4: one cache breakpoint at the end of the system prompt against a breakpoint at the end of every message,
on s05's chat trace with an unlimited cache: prompt tokens found, tokens written to the cache, and the input bill at a
write premium of 1.25 and reads at 0.1."""
from _traces import BLOCK, chat, leading, tokens
from lab.trace import chain

SYSTEM_BLOCKS = {}  # first block's hash -> blocks of that system prompt (96, 192 and 400 tokens)
for s, n in enumerate((6, 12, 25)):
    SYSTEM_BLOCKS[chain(0, f"sys{s}:0")] = n

trace = chat()

for name in ("system prompt only", "every message"):
    stored, found, written, bill = set(), 0, 0, 0.0
    for r in trace:
        cut = SYSTEM_BLOCKS[r.prefix[0]] if name == "system prompt only" else len(r.prefix)
        run = leading(r.prefix[:cut], stored.__contains__)
        new = cut - run
        stored.update(r.prefix[:cut])
        found, written = found + run * BLOCK, written + new * BLOCK
        bill += 0.1 * run * BLOCK + 1.25 * new * BLOCK + (r.prompt - cut * BLOCK)
    total = tokens(trace)
    print(f"{name:20} found {found / total:6.1%}  written {written / total:6.2%}  bill {bill / total:6.1%}")
