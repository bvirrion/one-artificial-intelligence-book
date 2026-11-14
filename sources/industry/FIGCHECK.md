# Book 19 figure check (each figure viewed on its own page at 130 dpi in the built PDF)

| Figure | Checked | Notes |
|---|---|---|
| fig:ind:from-dartmouth-to-expert-systems:perceptron | 2026-11-13 | caption sat beside the plot (no blank line before `\omcaption`, fixed); legend right-middle clears both lines |
| fig:ind:from-dartmouth-to-expert-systems:timeline | 2026-11-13 | pgfplots read `;` in a label as a separator (build error, fixed in `fig_history.py`); labels drifted from their marks (connectors added); same-year marks overlapped (side by side now); first-winter note overlapped a label (moved to the band's foot) |
| fig:ind:from-dartmouth-to-expert-systems:chaining | 2026-11-13 | ok; printed code lines over 94 characters wrapped on the facing page (shortened in all steps) |
| fig:ind:the-statistical-turn-and-the-neural-revival:curve | 2026-11-13 | ok; legend lower right clears both lines |
| fig:ind:the-statistical-turn-and-the-neural-revival:ctf | 2026-11-13 | ok; arrows and labels clear |
| fig:ind:the-statistical-turn-and-the-neural-revival:ilsvrc | 2026-11-13 | the "9.75 points" note sat on the runner-up line (moved above it, right of the arrow) |
| fig:ind:the-transformer-era:timeline | 2026-11-13 | marks of close dates merged into a bar (mark size cut to 1.4pt); placed after the table it draws (was in the last section) |
| fig:ind:the-transformer-era:exact | 2026-11-13 | legend covered the per-digit curve at sizes 4-5 (moved outside, right; axis narrowed) |
| fig:ind:the-transformer-era:arxiv | 2026-11-13 | legend covered the "June 2017 paper" note (note moved down, line shortened) |
| fig:ind:the-scaling-record:compute | 2026-11-13 | legend covered the $10^{26}$ label and line (moved outside, right; axis narrowed) |
| fig:ind:the-scaling-record:tokens | 2026-11-13 | labels crossed the frame, the dashed line and each other (Gopher/PaLM, Chinchilla/LLaMA-65B): per-label anchors from `fig_scaling.py`, line label moved below the line |
| fig:ind:the-scaling-record:hardware | 2026-11-13 | labels crossed the fit line and the frame (per-label anchors); y ticks 10/20/50/100 in place of powers of ten |
| fig:ind:kinds-of-lab:kinds | 2026-11-13 | legend covered the 2015-2019 bars (moved outside, right); year labels touched (every other year) |
| fig:ind:kinds-of-lab:aliases | 2026-11-13 | OpenAI date label sat on the arrows and "controls" on a box edge (label moved above, boxes spaced) |
| fig:ind:open-and-closed-models:gradient | 2026-11-13 | bars ran past the last box (widths set from the box centres); otherwise clean |
| fig:ind:open-and-closed-models:gap | 2026-11-13 | open points (mint) and open record (blue) read as two series, and the two records looked alike in the legend: open points in light blue, closed record dashed |
| fig:ind:the-economics-of-compute:capex | 2026-11-13 | clean: bars grouped by year, legend outside, Microsoft's June year-end in the legend |
| fig:ind:the-economics-of-compute:lives | 2026-11-13 | clean: three step lines distinguishable by colour and dash; drops at years 4 and 5 visible |
| fig:ind:the-economics-of-compute:tco | 2026-11-13 | clean: crossings readable; the two owning curves share a colour by design (dash for the 6-year life) |
| fig:ind:the-hardware-supply-chain:chain | 2026-11-13 | memory and assembly boxes overflowed their tops (three wrapped lines in 2.35 cm): boxes widened to 2.9 cm, two-line labels; arrows clear |
| fig:ind:the-hardware-supply-chain:hhi | 2026-11-13 | clean: four bars on one scale, 1 800 line labelled, foundry whisker small but visible; caption wording fixed |
| fig:ind:the-hardware-supply-chain:power | 2026-11-13 | clean: two series by colour, dash and marker; 2035 and 2028 ranges as whiskers; legend clear of data |
| fig:ind:data-markets:revenue | 2026-11-13 | legend inside covered Shutterstock's 2023-2024 points: legend moved outside right, axis narrowed |
| fig:ind:data-markets:quality | 2026-11-13 | label "11" touched the top border: ymax raised to 22; rater counts readable on the first curve |
| fig:ind:business-models:prices | 2026-11-13 | legend entry with a line break failed to build (align=left added); powers-of-ten tick labels replaced by 0.1 to 30 |
| fig:ind:business-models:margin | 2026-11-13 | clean: two curves by colour and dash, zero line drawn; the tail's fall is steep at the right edge by design |
| fig:ind:business-models:filed | 2026-11-13 | first statement sat on the y axis (xmin moved left); legend clear of the data |
| fig:ind:project-a-cost-model-of-a-training-run:bill | 2026-11-13 | stacked boxes touched each other (spacing widened); every box names where its numbers come from |
| fig:ind:project-a-cost-model-of-a-training-run:life | 2026-11-13 | clean: three curves by colour and dash; legend clear of the trillion-token line, which passes training in month 11 |
| fig:ind:project-a-cost-model-of-a-training-run:tornado | 2026-11-13 | Llama's price bar ran past xmin (moved to -55) and under the legend (legend moved above the axis); bars read in the order of the output |
| fig:ind:project-a-cost-model-of-a-training-run:mc | 2026-11-13 | P10/P50/P90 labels sat on the top border (ymax raised to 980); lines at 83.4, 114.9, 154.1 as printed |
| fig:ind:the-eu-ai-act:tiers | 2026-11-13 | boxes overlapped where text wrapped (spacing and minimum heights raised, model boxes widened); two tracks separated by the dashed line |
| fig:ind:the-eu-ai-act:compute | 2026-11-13 | legend covered two models (moved to the empty upper right); the 10^25 label sat on a tick (moved above the axis); every point matches s03 and s04 |
| fig:ind:the-eu-ai-act:timeline | 2026-11-13 | red lines hid the 2027 and 2028 tick labels and the curved arrows crossed labels (red lines start below the labels, arrows replaced by "was" dates, "as of" moved to the caption) |
| fig:ind:regulation-elsewhere:thresholds | 2026-11-13 | every number at its provision's row, as in s02; the 62 Epoch AI ticks match epoch.csv; condition labels clear of the markers |
| fig:ind:regulation-elsewhere:timeline | 2026-11-13 | labels were tiny, blue on blue lines and overlapped (EO 14148/14179 on EO 14365, CETS 225 on Paris, the 2027 labels on the frame): scriptsize in ink, anchors set per label; dates match s01 and s05 |
| fig:ind:copyright-and-training-data:questions | 2026-11-13 | labels of rulings on the same day sat on the second marker (points on one day now step right, labels start clear of them); 26 markers match rulings.csv and s04's lists by question |
| fig:ind:copyright-and-training-data:years | 2026-11-13 | bars match s05's table year by year; legend entries were centred (now left-aligned) |
| fig:ind:privacy-and-liability:chain | 2026-11-13 | arrow labels sat on the boxes and the arrows were too short (labels moved into the boxes, boxes spaced); spans match the prose of sections 15.1-15.5 |
| fig:ind:privacy-and-liability:questions | 2026-11-13 | legend covered the liability bar (moved above the axis); bars match s05's second table question by question |
| fig:ind:standards-and-voluntary-commitments:matrix | 2026-11-13 | squares match s03's matrix cell by cell; dots match the heading column (o3/Claude 4/Gemini/Llama rows, Grok 4 content only); tick ellipses replaced by explicit lists |
| fig:ind:standards-and-voluntary-commitments:who | 2026-11-13 | the institute's pre-deployment bar crossed the release line (label split over two lines); lanes match the prose of 16.3-16.4 |
| fig:ind:the-map-of-roles:profile | 2026-11-13 | markers match s03's qualification counts for the five families (e.g. research engineer: machine learning 74 %, language models 61 %, reinforcement learning 51 %); legend above the axis |
| fig:ind:the-map-of-roles:map | 2026-11-13 | cells match s07's matrix; the frames' axis-wide `nodes near coords` printed a second number over framed cells (moved to the matrix plot only); frames match the starred cells |
| fig:ind:research-scientist:phd | 2026-11-13 | bars match s03's research-scientist rows (Anthropic 4/1/0/2/10, OpenAI 0/5/0/0/23, Cohere 0/0/0/0/1, Scale AI 0/0/0/3/2); xAI has no row, stated in the caption |
| fig:ind:research-scientist:venues | 2026-11-13 | points match s04 (NeurIPS 2020 submissions only, ICML submissions only for 2026, NeurIPS 2022 left out as in the dated box); rates within 24.5-31.9 % |
| fig:ind:research-engineer:confusion | 2026-11-13 | cells match s02's table row by row (pretraining 3/0/0/5/0 ... no team 0/32/4/21/0); diagonal is the 58 agreements |
| fig:ind:research-engineer:lines | 2026-11-13 | covered shares match s04 (77/55/51/70/52 %); the four uncovered groups sum s05's kinds per team as the caption states; bars reach 100 % |
| fig:ind:infrastructure-kernels-and-inference-engineers:tools | 2026-11-13 | 84 cells match s04's table column by column (kernels 31/25/12/6/0/6/19/0/6/6/0/0/19/6 ... networking 54/15/0/23/0/0/0/0/0/0/0/31/15/46); column order kernels, inference, platforms, data centres, security, networking as s04 |
| fig:ind:infrastructure-kernels-and-inference-engineers:wages | 2026-11-13 | ranges and medians match s05 and the dated box ($82,460-$214,670, median $135,980; $82,200-$230,630, median $140,300) |
| fig:ind:applied-ai-and-data-science:profiles | 2026-11-14 | 70 cells match s02's table column by column (data science 44/94/0/100/44/22/17/83/89/61 ... software 28/50/3/72/30/25/11/13/67/51); columns in s02's group order |
| fig:ind:applied-ai-and-data-science:ranges | 2026-11-14 | quartile bands match s04 plus half a band (research scientist 315/425/445 ... business 235/275/335); caption says bands and three states |
| fig:ind:building-a-public-record:score | 2026-11-14 | 180 cells match s05's score dictionary project by project (column sums 35/34/33/7/0 as s05's table); row labels B<book> <chapter number> in record_audit.csv order |
| fig:ind:building-a-public-record:path | 2026-11-14 | schematic, no data: six boxes in the order the prose gives (result, named, published, clean copy, rerun, compare) |
| fig:ind:choosing-a-team:month | 2026-11-14 | by_month.csv matches s03 at months 6/11/12/13/18/24/36/48 (A 150/275/400/425/600/800/1200/1600; B 100/183.3/400/433.3/...; B cash 100/183.3/200/216.7/...); step at the cliff month 12 |
| fig:ind:choosing-a-team:paths | 2026-11-14 | percentiles.csv P10/P50/P90 match s04 (A 1355/1533/1917, B 883/1185/2601) and s05 (B with liquidity 800/1079/2025); P1-P31 of the dashed line at 800 (forfeited); P99 of B 7263.6 off the axis, said in the caption |
| fig:ind:project-your-portfolio-plan:coverage | 2026-11-14 | coverage.csv matches s07's table (best 0/39/54/67/75/82/88/92/95/96 %, greedy 0/39/47/54/59/74/87/90/94/96 % at 0-360 h); dotted line at the stop, 240 h |
| fig:ind:project-your-portfolio-plan:timeline | 2026-11-14 | six bars of 4 weeks from week 0 in s08's order (B3 ch. 30, B6 ch. 26, B7 ch. 28, B9 ch. 30, B13 ch. 28, B18 ch. 7), ending at week 24 = 2027-05-02 |
