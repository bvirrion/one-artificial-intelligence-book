"""Exercise 3: which of the five planted upstream faults does the schema catch on day 300?"""
from lab.shopworld import FAULTS, inject
from labels import infer_schema, validate, world

w, o, _ = world()
schema = infer_schema(o[o.day < 240])
for fault in FAULTS:
    day = inject(o, fault, 300)
    day = day[day.day == 300]
    problems = validate(day, schema)
    print(f"{fault:17s} {len(day):5,} rows: {'; '.join(problems) or 'valid'}")
print("duplicate order ids on the duplicated day:",
      int(inject(o, "duplicates", 300).query("day == 300").order_id.duplicated().sum()))
