"""Exercise 3: how many anchors a detector lays down."""
for name, (h, w, stride, k) in {"this chapter, 64 x 64": (64, 64, 8, 3),
                                "Faster R-CNN, 600 x 1000": (600, 1000, 16, 9)}.items():
    rows, cols = h // stride, w // stride
    print(f"{name}: {rows} x {cols} cells x {k} = {rows * cols * k} anchors")
