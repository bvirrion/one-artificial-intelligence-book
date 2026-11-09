import json

from lab.pipeline import PipelineConfig, run_pipeline


def conserved(report):
    """The conservation check: each stage's input is the previous stage's output, each stage's input is its output
    plus what it removed, and every page has exactly one fate. Returns what does not add up."""
    wrong, rows = [], report.funnel
    for prev, row in zip(rows, rows[1:], strict=False):
        if row["in"] != prev["out"]:
            wrong.append(f"{row['stage']} reads {row['in']:,} but {prev['stage']} wrote {prev['out']:,}")
    for row in rows:
        gone = sum(row["removed"].values())
        if row["in"] != row["out"] + gone:
            wrong.append(f"{row['stage']}: {row['in']:,} in, {row['out']:,} out, {gone:,} removed")
    gone, first, last = sum(sum(row["removed"].values()) for row in rows), rows[0]["in"], rows[-1]["out"]
    kept = sum(f == "kept" for f in report.fate.values())
    if first != last + gone or len(report.fate) != first or kept != last:
        wrong.append(f"{first:,} pages: {last:,} out and {gone:,} removed; {len(report.fate):,} fates, {kept:,} kept")
    return wrong


report = run_pipeline(PipelineConfig(out="pretraining-09/lab"))  # the stages of s09, moved into lab/pipeline.py
print(report.table())
print("conservation:", conserved(report) or "every page accounted for, once")
summary = json.loads(report.to_json())
print("the report as JSON, without the funnel:", {k: v for k, v in summary.items() if k != "funnel"})
