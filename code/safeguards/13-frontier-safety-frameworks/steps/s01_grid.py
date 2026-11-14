"""Four published frameworks asked the same seven questions. Each answer is a short paraphrase
of the current document, with the id of its row in the chapter's source ledger."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Answer:
    text: str
    ledger: str  # the row of sources/safeguards/13-frontier-safety-frameworks.md


QUESTIONS = ("version", "risks", "levels", "cadence", "if crossed", "who decides",
             "outside check")

GRID = {
    "Anthropic RSP": (
        Answer("3.4, in effect from 8 July 2026", "F2"),
        Answer("chem/bio weapons, high-stakes misalignment, automated R&D", "F2"),
        Answer("capability thresholds, each with a company plan", "F2"),
        Answer("a risk report every 3-6 months, plus off-cycle updates", "F3"),
        Answer("the plan's mitigations, argued in a strong case for safety", "F2"),
        Answer("CEO and Responsible Scaling Officer approve the report", "F3"),
        Answer("external reviewers, selected with the LTBT's approval", "F3")),
    "OpenAI Preparedness": (
        Answer("Version 2, updated 15 April 2025", "F5"),
        Answer("bio and chem, cybersecurity, AI self-improvement", "F5"),
        Answer("High and Critical", "F5"),
        Answer("every covered model before deployment; a checkpoint if needed", "F6"),
        Answer("High: safeguards to deploy; Critical: also in development", "F5"),
        Answer("Leadership, on the Safety Advisory Group's recommendation", "F6"),
        Answer("the Board's Safety and Security Committee", "F6")),
    "Google DeepMind FSF": (
        Answer("3.1, published 17 April 2026", "F7"),
        Answer("CBRN, cyber, harmful manipulation, ML R&D, misalignment", "F7"),
        Answer("critical capability levels, alert thresholds below them", "F7"),
        Answer("early-warning evaluations, run more often if progress is fast", "F7"),
        Answer("alert: a response plan; level: deploy only on a safety case", "F8"),
        Answer("the appropriate governance function", "F8"),
        Answer("external experts and governments, where appropriate", "F8")),
    "Meta SSF": (
        Answer("2.1, October 2026", "F9"),
        Answer("chem and bio, cybersecurity, loss of control", "F9"),
        Answer("Critical, High, Moderate or lower", "F9"),
        Answer("throughout development, against a reference class", "F9"),
        Answer("High: mitigate to release; Critical: go on only if acceptable", "F9"),
        Answer("Chief AI Officer and Director of Alignment and Risk", "F9"),
        Answer("a published preparedness report for each release", "F9")),
}

for i, question in enumerate(QUESTIONS):
    print(question)
    for name, answers in GRID.items():
        print(f"  {name:20} {answers[i].text} [{answers[i].ledger}]")
cells = [a for answers in GRID.values() for a in answers]
print(f"{len(cells)} cells, {sum(bool(a.ledger) for a in cells)} with a ledger row,"
      f" {len({a.ledger for a in cells})} rows used")
