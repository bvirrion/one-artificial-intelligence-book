from suites import SUITES, build, load

for name in SUITES:
    code, data = build(name), load(name)  # the suite in code, and read back from its file
    print(f"{name:<10} {len(data.items)} items  grader {data.grader.name:<8} "
          f"fingerprint {data.fingerprint()}  equal to the code's: "
          f"{data.fingerprint() == code.fingerprint()}")
    print(f"  {data.items[0].prompt!r}  target {data.items[0].target!r}")
