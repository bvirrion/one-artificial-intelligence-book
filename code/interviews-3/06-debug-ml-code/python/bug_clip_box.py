def clip_box(box, width, height):
    """Clip a box (x0, y0, x1, y1), corners inclusive, to an image of width x height."""
    x0, y0, x1, y1 = box
    return (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
