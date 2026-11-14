"""Exercise 3: who signed the 2023 commitments and the 2024 Seoul commitments, and where the six
developers of the chapter's cards stand. The two lists spell one company differently, so the
join is made twice: on the names as printed, then on names mapped to one spelling."""
from common import step

s = step("s04_commitments.py")
rows = {m["id"]: set(m["signers"].split(";")) for m in s["load"]("commitments.csv")}
wh, seoul = rows["WH1"], rows["SE2"]
print(f"as printed:  2023 {len(wh)}  Seoul {len(seoul)}  both {len(wh & seoul)}",
      f" 2023 only: {', '.join(sorted(wh - seoul)) or 'none'}")
ALIAS = {"Inflection AI": "Inflection"}
seoul = {ALIAS.get(n, n) for n in seoul}
print(f"one spelling: 2023 {len(wh)}  Seoul {len(seoul)}  both {len(wh & seoul)}",
      f" 2023 only: {', '.join(sorted(wh - seoul)) or 'none'}")
for c in s["cards"]:
    name = s["SIGNER"].get(c["developer"], c["developer"])
    print(f"{c['developer']:16} 2023 {'yes' if name in wh else 'no':4} Seoul",
          "yes" if name in seoul else "no")
