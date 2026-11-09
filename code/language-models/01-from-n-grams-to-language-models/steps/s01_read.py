from lab.data import DATA

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
alphabet = sorted(set(text))
print(f"{len(text)} characters, {len(alphabet)} different ones")
print(repr(text[:110]))
