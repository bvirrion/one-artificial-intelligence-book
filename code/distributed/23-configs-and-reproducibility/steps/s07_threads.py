"""A new file: Book 6 chapter 13 measured what the thread count does to the bits. Here it is a suspect: the same
config, run in child processes that differ only in the number of threads."""
from tiny import TrainConfig, run_child

config = TrainConfig()
base = run_child(config, OMP_NUM_THREADS="1")
for threads in ("1", "2", "4"):
    run = run_child(config, OMP_NUM_THREADS=threads)
    print(f"{threads} thread(s): weights {'same' if run.weights == base.weights else 'different'}, "
          f"val {'same' if run.val == base.val else 'different'}, captured threads {run.captured['torch_threads']}")
