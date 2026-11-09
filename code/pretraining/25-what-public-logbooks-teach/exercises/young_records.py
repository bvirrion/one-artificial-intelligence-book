import math

HOUR = 3600.0


def overhead(save, interval, mtbf, restart):
    """Share of wall time over the work: a save every `interval` seconds of work, and failures every `mtbf`
    seconds of wall time, each losing half a segment and a save, and a restart (the plan of ch. 24)."""
    base = 1 + save / interval
    lost = (interval + save) / 2 + restart
    return base / (1 - lost / mtbf) - 1


RECORDS = [  # name, the job's seconds between failures, save seconds, the team's interval, restart seconds
    ("BLOOM, 1.5 GPUs a week", 7 * 24 * HOUR / 1.5, 40.0, 100 * 105.0, 600.0),
    ("BLOOM, 1 GPU a week", 7 * 24 * HOUR, 40.0, 100 * 105.0, 600.0),
    ("BLOOM, 2 GPUs a week", 7 * 24 * HOUR / 2, 40.0, 100 * 105.0, 600.0),
    ("OPT, notes: 2 machines a day", 12 * HOUR, 60.0, 250 * 33 * 86400 / 143052, 70 * 60.0),
    ("OPT, table: 38 in 56 days", 56 * 24 * HOUR / 38, 60.0, 250 * 33 * 86400 / 143052, 70 * 60.0),
]
print(f"{'record':30s}{'MTBF h':>8s}{'team min':>10s}{'Young min':>11s}{'team':>8s}{'Young':>8s}")
for name, mtbf, save, team, restart in RECORDS:
    young = math.sqrt(2 * save * mtbf)
    print(f"{name:30s}{mtbf / HOUR:8.1f}{team / 60:10.0f}{young / 60:11.0f}"
          f"{overhead(save, team, mtbf, restart):8.2%}{overhead(save, young, mtbf, restart):8.2%}")
print("restarts: BLOOM 10 min, assumed; OPT 70 min, its logbook; saves: BLOOM 40 s, its chronicle; OPT 60 s, assumed")
