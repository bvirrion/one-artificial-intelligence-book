"""Two parabolas, the same slope at the same point, the same step."""


def run(curvature, bottom, factor=0.5, x=1.0, steps=6):
    trail = [x]
    for _ in range(steps):
        slope = curvature * (x - bottom)
        x = x - factor * slope
        trail.append(x)
    return trail


for curvature, bottom in ((1.0, 0.0), (10.0, 0.9)):
    print(f"curvature {curvature:>4}, bottom at {bottom}: slope at 1 is {curvature * (1 - bottom):.1f}")
    print("  x:", [round(v, 3) for v in run(curvature, bottom)])
