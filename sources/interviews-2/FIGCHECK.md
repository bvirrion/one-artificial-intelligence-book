# Book 21 figure check

Every figure rendered with its page (pdftoppm at 60-90 dpi from `build/one_ai_book_21_interviews_2.pdf`, crops in
the scratch directory), read against its caption, the stem that cites it and the answer that reads it. The printed
tables and the values the answers quote are checked by `test_papers_as_printed` (ch. 21) and `test_q20` (ch. 23)
against the same helper that writes the CSVs. `tools/figdata.sh interviews-2` regenerates every CSV with no diff
(2026-11-27). One row per figure.

| figure | chapter | checked | defects found and fixed |
|---|---|---|---|
| fig:iv2:paper-discussion:a | 21 | 2026-11-27 | reader R7: the curves ended off the table's values; `iv_papers.a_curve` now ends both curves at step 10\,000 on the table (56.8 / 59.6), `a_curve.csv` regenerated and re-rendered 2026-11-27. Two curves that nearly coincide, as the planted flaw needs (one seed per arm, a gap within seed noise); the table's math row 56.8 against 59.6 matches the abstract and `a_curve.csv` |
| fig:iv2:paper-discussion:b | 21 | 2026-11-27 | the legend sat on the sweep's right end: moved above the plot with column spacing (earlier pass). Six tuned rates and one baseline square at 1e-4, as the method says; table 2.465 / 2.300, 80 / 70 % answered, 20 / 15 % hallucinated |
| fig:iv2:paper-discussion:c | 21 | 2026-11-27 | the legend overlapped the 2019 points: moved above the plot (earlier pass). The model's line falls after the crawl date (2024) while the baseline's does not, the planted contamination; table 55.0 / 50.2 % |
| fig:iv2:paper-discussion:d | 21 | 2026-11-27 | none. Agreement rises with the length difference between answers, the planted length bias; table 71.8 % against raters' 78 % |
| fig:iv2:paper-discussion:e | 21 | 2026-11-27 | none. Three measured gains and the fitted power law extrapolated to 1e22 on log axes, legend in the empty lower left; table rows match `e_gains.csv` |
| fig:iv2:paper-discussion:f | 21 | 2026-11-27 | none. Two curves that differ by a few per cent of steps, as the answers need (savings 4.3, 3.4 and 5.0 % across three seeds); the table matches `f_curves.csv` and the abstract's 4.2 % mean |
| fig:iv2:research-judgement:proxy | 23 | 2026-11-27 | recipe 1's label sat against recipe 5's and read as "51": recipe 1 drawn by a second plot with its label below right. Recipe 2 is best in both runs, 6 second in the proxy and eighth in the full run, 3 below the proxy median and second in the full run, as the answer says (checked by `test_q20`) |
