"""Exercise 4: which language does each sub-family name most, and how often is Rust named
beside or instead of C++?"""
from common import step

s = step("s04_languages.py")
langs = ["Python", "C++", "Rust", "Go", "Java or Scala", "TypeScript"]
for sub, short in s["SUBS"].items():
    top = max(langs, key=lambda t: s["share"][sub, t])
    r, c = s["share"][sub, "Rust"], s["share"][sub, "C++"]
    ratio = f"{r / c:.1f}" if c else "-"
    print(f"{short:9} top {top:7} {s['share'][sub, top]:4.0%}; Rust {r:4.0%}, C++ {c:4.0%}, Rust/C++ {ratio}")
