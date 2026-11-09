# 9. Project: Compress an Image and Rank a Small Web --- brief and source ledger

## Brief

- **Kind.** project (20 pp)
- **Hook.** One photograph kept at a thirteenth of its numbers, with 14 per cent error. Then 177 chapters of a real book series ranked by the links between them, in 24 multiplications.
- **Sections.** The goal and the acceptance test; Stage 1: a photograph as a matrix; Stage 2: the error we can predict; Stage 3: back to bytes; Stage 4: against JPEG; Stage 5: a small web; Stage 6: leaks and traps; Stage 7: damping; Stage 8: a real link graph; What this does not prove.
- **Defines.** stochastic matrix; Markov chain; stationary distribution; PageRank; damping factor; dangling node.
- **Uses (defined elsewhere).** power iteration, Rayleigh quotient (ch. 6); SVD, Eckart--Young (ch. 7).
- **Listing arc.** Acceptance: (1) the measured error of compress equals the Eckart--Young tail to 1e-9; (2) the rank vector matches a direct linear solve and networkx.pagerank to 1e-8, sums to 1, and has every page above (1 - d)/n; (3) mutant tests: dropping the clip, the dangling fix or the damping each makes a named assertion fail; s01 load china.jpg, grey, 427 by 640 (trial); s02 SVD and the spectrum; s03 rank-k rebuild and storage: k(m + n + 1) numbers; s04 error against ratio (trial, grey: rank 1 0.292 at 256:1; rank 20 0.136 at 12.8:1; rank 50 0.103 at 5.1:1; rank 100 0.074 at 2.6:1; both error columns agree exactly); s05 back to uint8 without a clip: values of 256 wrap to 0 (ch. 1) and bright pixels turn black; s06 count real bytes: float32 factors against the 8-bit original; the honest ratio is a quarter of the naive one; s07 Pillow's JPEG at the same size: compare PSNR. Expect SVD to lose, and report it. The lesson is what a global low-rank model cannot do against local transforms; s08 a web of eight pages by hand: the link matrix, its columns summing to 1; s09 power iteration on it; s10 a page with no links out: the total falls below 1, and all ranks drain to 0; s11 a spider trap: two pages linking only to each other collect everything; s12 damping d and the dangling fix; the rate is at most d; s13 the real graph: data/mathematics/math_links.csv (trial: 177 chapters of One Math Book, 833 edges, 16 dangling; 24 iterations to 1e-10 at d = 0.85); s14 rank against in-degree: not the same order (trial: a chapter with 38 links in ranks sixth, behind one with 9); s15 the acceptance checks: direct solve and networkx; s16 iterations against d from 0.5 to 0.99, predicted and measured; Laptop: SVD of 427 by 640 takes about 0.07 s on one thread (trial); the whole chapter reruns in well under a minute
- **Staged failures.** wrong: uint8 wrap-around without a clip; nolearn: a dangling page drains all rank; wrong: a spider trap takes everything; wrong: naive compression ratio ignoring the storage type
- **Figures.** photo at ranks 1, 5, 20, 50 and the original (JPEG files written by the figure script under figdata/mathematics/09-*/; credit in the caption); chart: error against ratio, SVD and JPEG; schematic: the eight-page web with ranks; chart: iterations against damping, predicted and measured
- **Data.** china.jpg (bundled with scikit-learn, CC BY 2.0, attribution). data/mathematics/math_links.csv: chapter-to-chapter term links of the English One Math Book, about 833 rows, derived by a script kept beside it, CC BY-NC-SA 4.0, nothing downloaded.
- **Weekend problem.** Rank the chapters. Named result: the 0.85 budget, the worst-case iterations ln(eps)/ln(d) against the 24 measured, and why the real graph beats the bound.
- **Facts to verify.** Brin and Page 1998 (WWW7): the formula and d = 0.85, read the paper. Google in tools/firm_names.txt with a ledger row, and no claim about today's ranking; Flickr licence for the photo; JPEG standard reference (ITU T.81); networkx.pagerank docs

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Brin and Page 1998, Computer Networks 30(1-7), 107-117: PageRank with damping d, "usually we set d = 0.85", formula (1-d) + d(...), random surfer gets bored; the prototype is Google | Slide transcription of the paper at the University of Ottawa | https://www.site.uottawa.ca/%7Ediana/csi4107/Google_SearchEngine.pdf | 2026-11-05 | Slides read through pdftotext. The paper's own hosts were not reachable or are scans (infolab.stanford.edu refused; the Stanford PDF is a CCITT scan), so the formula is from this transcription | Stage 5, dated box |
| F2 | networkx.pagerank: alpha=0.85 default, tol=1e-06, max_iter=100; dangling share follows personalization, uniform by default | networkx reference | https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html | 2026-11-05 | Signature read | Stage 8, dated box |
| F3 | CCITT Rec. T.81 (09/92), Digital compression and coding of continuous-tone still images: samples "grouped into 8 x 8 blocks", each transformed by the forward DCT | W3C copy of the standard | https://www.w3.org/Graphics/JPEG/itu-t81.pdf | 2026-11-05 | Read through pdftotext: title, date and clause on the blocks | Stage 4 |
| F4 | Formula with (1-d) and no division by n does not sum to 1, while the same source says the sum is 1 | Slide transcription as F1, which writes both | https://www.site.uottawa.ca/%7Ediana/csi4107/Google_SearchEngine.pdf | 2026-11-05 | "PR(A) = (1-d) + d(...)" and "the sum of all web pages' PageRank = 1", on one slide | Dated box, worded as "some published formulas" |
| dat:mth:project-svd:085 | d = 0.85 is the usual value; networkx defaults to it | F1, F2 | see F1, F2 | 2026-11-05 | as above | dated box |

## Not from a source

- `data/mathematics/math_links.csv`: derived by `data/mathematics/make_math_links.py` from the English One Math Book. Nothing downloaded.

## What the experiments changed

- The real graph is 170 chapters, 832 links, 9 dangling, 25 steps (the brief's trial: 177, 833, 16, 24). The graph has chapters that appear in any link: 22 chapters take part in none.
- The graph has no cycles at all, longest chain 14, and |lambda_2| = 0.3827 predicts 24.0 steps. That became Part III of the problem, in place of a vaguer "why it beats the bound".
- JPEG wins by 7 to 36 dB. Storing the factors in 8 bits costs nothing in PSNR, and JPEG still leads by 3.4 to 8.2 dB. Blocks alone do not help; a shared basis helps slightly. The chapter says the gap was not divided among the codec's remaining stages.
- The eight-page web was changed so that all stages share one healthy web: the first draft had a closed group {0, 1, 2}, which trapped rank in stage 5.
- The top chapter stays on top in only 11 of 20 runs with 10% of links dropped, though the order's correlation stays above 0.97.
- The brief's name Google stays out of `tools/firm_names.txt`: appending it could turn other books' gates red. The print names it once, with F1.
