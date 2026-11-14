# 27. Measuring Impact --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Support tickets fell by a fifth after the assistant launched in March. They also fell by a fifth the March before, without it. Showing what an AI system changed needs a comparison it did not choose, and most of the machinery is the online experiment of Book 15.
- **Sections.** What changed, and compared with what; Before and after; A holdout; Proxies and outcomes; Time saved.
- **Defines.** impact metric; proxy metric.
- **Uses (defined elsewhere).** hypothesis test, paired test, power (B11 ch. 2); A/B test, sample-ratio mismatch, peeking (B15 ch. 22: forward pointer); difference-in-differences (B15 ch. 23: forward pointer); confidence interval, bootstrap (B1 ch. 21); Goodhart's law (B9 ch. 10).
- **Listing arc.** s01_desk: a simulated support desk with seasonality and a growing customer base (new file); s02_before_after: tickets before and after launch: a fifth fewer; s03_last_year: the same weeks a year earlier: the same fall; s04_holdout: a random holdout of customers without the assistant: the difference with an interval; s05_power: how long the holdout must run to see the true effect (Book 11 ch. 2 recalled); s06_proxy: deflection rate up, resolution down: a proxy that moved the wrong way; s07_time_saved: time saved per ticket from logs, with the tickets that came back; s08_report: the impact report: effect, interval, what it rests on
- **Staged failures.** wrong: a before-after comparison that measures the season; wrong: a proxy metric that improves while the outcome worsens
- **Figures.** chart: tickets per week over two years with the launch marked; chart: estimated effect with intervals against holdout length
- **Data.** simulated support desk generated and seeded in the script, said so in print; no download
- **Weekend problem.** Did the assistant save money: effect, interval, costs to the named result, the net saving per month with its interval, and the holdout length that would make its sign certain at 95 %.
- **Facts to verify.** dated: one or two published field studies of AI assistants' measured impact (for example Brynjolfsson, Li and Raymond, Generative AI at work, NBER w31161), stated as published

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Erik Brynjolfsson, Danielle Li and Lindsey R. Raymond, "Generative AI at Work", NBER Working Paper 31161, April 2023, revised November 2023: the staggered introduction of a generative AI-based conversational assistant, using data from 5,179 customer support agents; access to the tool increases productivity, measured by issues resolved per hour, by 14 % on average, including a 34 % improvement for novice and low-skilled workers, but with minimal impact on experienced and highly skilled workers | NBER working paper page (abstract) | https://www.nber.org/papers/w31161 | 2026-11-14 | read (abstract) | dat:ag:measuring-impact:field; omsources |
