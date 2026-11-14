"""The desktop, as the pixels of a screenshot and as an accessibility tree."""
from lab.desktop import Desktop, centre

d = Desktop(seed=1)
image = d.render()
print(f"screen: {image.width} x {image.height} pixels, {len(image.tobytes()):,} bytes")
for node in d.tree():
    rest = {k: v for k, v in node.items() if k not in ("id", "role", "name", "box")}
    print(f"{node['id']:>2} {node['role']:<8} {node['name']:<12} {node['box']!s:<21} {rest}")

send = next(node for node in d.tree() if node["name"] == "Send")
x, y = send["box"][0] + 4, centre(send["box"])[1]
print(f"a pixel of Send, at ({x}, {y:.0f}): {image.getpixel((x, y))}")
