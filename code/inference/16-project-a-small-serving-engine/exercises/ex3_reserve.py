"""Reserving every block at admission against taking each as the sequence reaches it, on s10's trace: the block-time
each holds, if a request writes its output at a steady pace and its prefill takes no time."""
import math

from lab.trace import chat_trace

B = 16
trace = chat_trace(40.0, 4.0, seed=3)
reserved = used = 0.0
for r in trace:
    life = r.output  # in steps of one token
    reserved += math.ceil((r.prompt + r.output) / B) * life
    used += sum(math.ceil((r.prompt + k + 1) / B) for k in range(r.output))
print(f"{len(trace)} requests: block-steps reserved {reserved:,.0f}, used {used:,.0f}; "
      f"reserving holds {reserved / used - 1:.1%} more")
worst = max(math.ceil((r.prompt + r.output) / B) for r in trace)
print(f"the largest request reserves {worst} blocks; 8 slots of it would hold {8 * worst} of the pool's 2,048")
