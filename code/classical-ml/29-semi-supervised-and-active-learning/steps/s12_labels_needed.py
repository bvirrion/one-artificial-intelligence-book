import numpy as np
from s01_curve import digits
from s08_active import least_confident, random_order, run
from s09_strategies import committee, entropy, margin

if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    print("labels needed to reach 0.90 test accuracy, over 10 draws (batches of 5, budget 400)")
    print("method            median   fastest   slowest")
    for name, score in (("random", random_order), ("least confident", least_confident), ("entropy", entropy),
                        ("margin", margin), ("committee", committee)):
        need = [run(Xp, yp, Xt, yt, score, s, budget=400, stop=0.90)[0][-1][0] for s in range(10)]
        print(f"{name:16s}  {np.median(need):6.1f}   {min(need):7d}   {max(need):7d}")
