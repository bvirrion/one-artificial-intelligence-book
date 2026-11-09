import csv

from lab.runcache import ROOT

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
opt = [r for r in rows if r["run"] == "OPT"]
failures = sum(r["class"] in ("hardware", "hang") for r in opt)
acted = sum(r["action"] not in ("other", "wait") for r in opt)  # rows where someone restarted or changed the job
gpu_hours = 992 * 24 * 56  # 124 machines of 8 GPUs for 56 days, by the logbook's command lines and dates
print(f"OPT logbook rows: {failures} failures and {acted} rows that act on the job in 56 days; "
      "the notes say about 90 restarts")
print(f"{'source of the count':44s}{'failures':>9s}{'GPU-hours between':>19s}")
print(f"{'our table: hardware and hang rows':44s}{failures:9d}{gpu_hours / failures:19,.0f}")
print(f"{'OPT notes: about 2 machines down a day':44s}{2 * 56:9d}{gpu_hours / (2 * 56):19,.0f}")
print(f"{'OPT paper: over 100 hosts cycled in 2 months':44s}{100:9d}{992 * 24 * 60 / 100:19,.0f}")
print(f"{'BLOOM paper: 1 to 2 GPUs a week, 384 GPUs':44s}{'1.5/wk':>9s}{384 * 24 * 7 / 1.5:19,.0f}")
print(f"{'Llama 3: 419 unexpected stops, 16,384 GPUs':44s}{419:9d}{16384 * 24 * 54 / 419:19,.0f}")
