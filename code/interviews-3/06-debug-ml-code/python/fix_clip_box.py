def clip_box(box, width, height):
    """Clip a box (x0, y0, x1, y1), corners inclusive, to an image of width x height."""
    x0, y0, x1, y1 = box
    # the last pixel is width - 1, height - 1: corners are inclusive
    return (max(0, x0), max(0, y0), min(width - 1, x1), min(height - 1, y1))
