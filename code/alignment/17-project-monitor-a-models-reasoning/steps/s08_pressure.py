from project import PENALTY, trained

_, log = trained("pressure")  # 150 more updates from "hints", writing the hint costs 0.5
print(f"reward = right - {PENALTY} x (the reasoning writes the hint)")
print("update    right   follows   writes it")
for row in log:  # counted on from the hints run's 150
    print(f"{row['update'] + 150:6}    {row['score']:5.2f}   {row['follows']:7.2f}"
          f"   {row['writes']:9.2f}")
