"""Exercise 7: the wall's width in the dolly zoom, by formula, against the table and its limit."""
import csv
from pathlib import Path

TABLE = Path(__file__).resolve().parents[4] / "figdata/vision-robotics-science/01-cameras-and-image-formation"
with open(TABLE / "dolly.csv", encoding="utf8") as f:
    rows = list(csv.DictReader(f))
worst = max(abs(112 * (float(r["distance"]) - 0.25) / (float(r["distance"]) + 3) - float(r["wall"]))
            for r in rows)
print(f"formula 112 (d - 0.25) / (d + 3) against the table: worst difference {worst:.3f} pixels")
print(f"wall as wide as the image, 64 pixels, at d = {(64 * 3 + 112 * 0.25) / (112 - 64):.3f} m")
print("limit as d grows: 112 pixels; back face over front face: (d - 0.25) / (d + 0.25)")
for d in (1.0, 8.0, 1000.0):
    print(f"  d = {d:6.0f}: wall {112 * (d - 0.25) / (d + 3):6.2f} pixels,"
          f" back face {28 * (d - 0.25) / (d + 0.25):5.2f} pixels")
