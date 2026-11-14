from control import Pool, play

pool = Pool()
safety, usefulness = play(pool, 0.1, "swap", upfront=True, games=5000)
print("upfront auditing, the first 20 of 1,000 tasks audited; 5,000 games")
print(f"red team: swap the last two digits on a tenth of tasks   safety {safety:.3f}   "
      f"usefulness {usefulness:.2f}")
