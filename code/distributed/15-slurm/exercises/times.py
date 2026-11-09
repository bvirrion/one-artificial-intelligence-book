"""Exercise 1: what --time means, in the forms sbatch accepts, read by the stand-in's parser."""
from lab.minislurm import seconds

for text in ("10", "0:10", "10:00", "1:00:00", "2-0", "2-12", "1-2:30", "1-2:30:15"):
    print(f"--time={text:<10} {seconds(text):>8,} s")
