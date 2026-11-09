"""Exercise 6: the share of training time a known-good check costs when it runs inside the save."""
for name, check, every, step in (("this laptop (s09)", 0.049, 25, 0.019), ("a 10-min check, 100 steps of 106 s",
                                 600, 100, 106), ("the same, a check of 1 min", 60, 100, 106)):
    print(f"{name:40} {100 * check / (check + every * step):5.1f} per cent of the time")
