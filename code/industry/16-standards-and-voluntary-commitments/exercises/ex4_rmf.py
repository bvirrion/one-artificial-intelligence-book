"""Exercise 4: the AI RMF's subcategories and the Generative AI Profile's suggested actions by
function: each function's share, and actions per subcategory."""
from common import step

s = step("s06_standards.py")
fn = {r["name"]: int(r["count"].split(";")[1]) for r in s["fn"]}
total_sub, total_act = sum(fn.values()), sum(s["acts"].values())
for name, sub in fn.items():
    act = s["acts"][name]
    print(f"{name:8} subcategories {sub:2} ({sub / total_sub:5.1%})",
          f" actions {act:2} ({act / total_act:5.1%})  actions per subcategory {act / sub:.2f}")
