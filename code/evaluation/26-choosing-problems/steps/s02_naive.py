from ideas import Idea, career, rate

done = career(Idea())  # every idea run to completion, 2,000 simulated years
print(f"results per year: mean {done.mean():.2f}, sd {done.std():.2f}, "
      f"years with none {(done == 0).mean():.1%}")
print(f"by formula: {rate(Idea()):.2f} per year")
