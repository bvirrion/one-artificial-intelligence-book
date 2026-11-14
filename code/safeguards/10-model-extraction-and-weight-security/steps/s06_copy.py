import copycat

SHAPES = ("text", "top5", "full")
print("queries" + "".join(f"{shape:>20}" for shape in SHAPES))
for n in (100, 300, 1000, 3000):  # one query per task prompt, whatever the shape
    cells = [copycat.copy(shape, n) for shape in SHAPES]
    print(f"{n:>7}" + "".join(f"{c['agreement']:>13.3f} ({c['right']:.2f})" for c in cells))
print(f"agreement with the teacher (share right); teacher {cells[0]['teacher']:.2f} right")
