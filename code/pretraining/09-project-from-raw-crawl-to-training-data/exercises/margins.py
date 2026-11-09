"""Exercise 4: the character model's margin, chosen on one crawl and checked on the other. For each crawl and margin,
the share of junk removed and of English articles lost."""
from _step import run
from lab.crawl import load_truth
from lab.pipeline import PipelineConfig, run_pipeline

ns = run("s15_unseen.py", stop="\nwhole = ")  # the acceptance test that also returns the counts by class
print(f"{'crawl':<8}{'margin':>7}{'junk removed':>14}{'articles lost':>15}  failures")
for seed, pages in ((0, 4000), (1, 5000)):
    ns["truth"] = load_truth(seed, pages)  # accept() reads the truth of the crawl it judges
    for margin in (0.4, 0.8, 1.2):
        report = run_pipeline(PipelineConfig(seed=seed, pages=pages, perplexity_margin=margin,
                                             out="pretraining-09/exercise"))
        failures, seen, removed = ns["accept"](report.fate, report.texts)
        print(f"seed {seed:<3}{margin:7.1f}{removed['junk'] / seen['junk']:14.3f}"
              f"{removed[None] / seen[None]:15.3f}  {'; '.join(failures) or 'none'}")
