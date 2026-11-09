"""How much of a batch's pull comes from the rare ending moves, under each loss."""

for share, big, small in ((0.007, 21.0, 0.2), (0.007, 7.0, 0.2), (0.04, 3.0, 0.2)):
    squared = share * big / (share * big + (1 - share) * small)
    huber = share * 1.0 / (share * 1.0 + (1 - share) * small)
    print(f"endings {share:.1%}, error {big:4.1f} on them, {small} elsewhere: squared {squared:.3f}, Huber {huber:.3f}")
