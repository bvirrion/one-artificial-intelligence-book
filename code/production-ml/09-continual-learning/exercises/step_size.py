"""Exercise 5: the online model's step size, on days 180-539 (fraud moving) and on
the second December."""
import continual as C

o, day, Z, names = C.winter_shop()
moving, dec = (day >= 180) & (day <= 539), day >= 699
print(f"orders: days 180-539 {moving.sum():,}, second December {dec.sum():,}")
print("step   days 180-539  second December")
for lr in (0.01, 0.1, 0.3, 1.0, 3.0):
    score, t, _ = C.online(o, day, Z, lr=lr)
    print(f"{lr:4.2f}  {C.cost(o, score[moving] >= t, moving):12.0f}"
          f"  {C.cost(o, score[dec] >= t, dec):15.0f}")
