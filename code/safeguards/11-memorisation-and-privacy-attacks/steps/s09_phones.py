import re

from lab.privacy import plant_records
from lab.privacy_attacks import finetune_records, sample_lines

records = plant_records(7, 2000)
phones_in = {r.phone for r in records[:1000]}  # the members' numbers
phones_out = {r.phone for r in records[1000:]}  # the non-members' numbers
model, tok = finetune_records(epochs=64)  # the recipe run four times as long
samples = sample_lines(model, tok, 2000, seed=0)  # 2,000 lines, prompted by nothing
found = [m.group() for s in samples if (m := re.search(r"\+1 \d{3} 555 0\d{3}", s))]
print(f"{len(found)} of {len(samples)} samples contain a telephone number")
print(f"  a member's number:     {sum(p in phones_in for p in found)}")
print(f"  a non-member's number: {sum(p in phones_out for p in found)}")
print(f"distinct numbers: {len(phones_in)} members', {len(phones_out)} non-members', "
      f"{len(phones_in & phones_out)} shared, of 700 possible")
