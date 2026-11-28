"""The operators of the attention, profiled over 10 steps: the baseline's explicit mask and
softmax against SDPA. Which calls disappear, and which new ones appear?"""
import common  # noqa: F401
from lab.timing import profile_table
from project import Setup
from s06_attention import FusedAttention, with_attention

WATCH = ("bmm", "_softmax", "_softmax_backward_data", "masked_fill_", "div",
         "_scaled_dot_product_flash_attention_for_cpu",
         "_scaled_dot_product_flash_attention_for_cpu_backward")
for name, setup in (("baseline", Setup()), ("SDPA", with_attention(FusedAttention))):
    rows = {r["name"].removeprefix("aten::"): r for r in profile_table(setup.step, steps=10)}
    total = sum(r["self_s"] for r in rows.values())
    watched = sum(rows[op]["self_s"] for op in WATCH if op in rows)
    print(f"{name}: all operators {total * 100:.1f} ms a step, "
          f"the watched ones {watched * 100:.1f}")
    for op in WATCH:
        if op in rows:
            calls, ms = rows[op]["calls"], rows[op]["self_s"] * 100
            print(f"  {op:52s} {calls:4d} calls {ms:6.1f} ms a step")
