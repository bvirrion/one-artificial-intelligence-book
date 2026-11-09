# 2. Vectors --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** Ask a table of word counts which word is closest to energy. The dot product answers a, of, and, is, in, for every query. One division later the answer is kinetic, potential, gravitational.
- **Sections.** Arrays as points and directions; Length and distance; The dot product; Angle and orthogonality; Nearest words: dot against cosine; Random vectors in many dimensions.
- **Defines.** vector; norm; dot product; unit vector; orthogonal; cosine similarity; Cauchy--Schwarz inequality.
- **Uses (defined elsewhere).** word vectors, embeddings (Book 5 ch. 2 and 5: these are plain count vectors here, not called embeddings, with a pointer).
- **Listing arc.** s01 a Python list + list concatenates and an array + array adds: first the staged slip, then points and displacements in 2-D; s02 scaling and adding: a route as a sum of steps; s03 the norm: Pythagoras by loop, np.linalg.norm, distance as the norm of a difference; s04 the dot product by loop and with @; a * b is elementwise and is not it; s05 a.b = |a||b|cos(theta) checked numerically on pairs with known angles; the law-of-cosines proof follows; s06 orthogonal pairs, projection of a on b as a first look; ch. 5 owns projection; s07 real vectors: window counts on data/language-models/one_course_sample.txt (96 280 words), printed for a few words and contexts; s08 nearest by dot product: a, of, and, is, in for every query (trial, 2000 words by 500 contexts); s09 why: print the norms against word frequency. The instrumented reason, not the asserted one; s10 cosine: acid gives acids, ketone, carboxylic; energy gives kinetic, potential, gravitational; star gives faint, light, orbit; water gives and, the, it, air (trial). Print the bad queries too: raw counts are weak, and Book 5 ch. 2 improves them; s11 a word with no counts in the context set: division by zero, nan, and argsort quietly places it; guard it; s12 after normalising, squared distance is 2 - 2cos: both rankings agree (proposition and check); s13 all pairs at once: the normalised table times its transpose, checked against the double loop; s14 random vectors: the cosine has mean 0 and standard deviation about 1/sqrt(d), measured for d from 2 to 10 000. A result ch. 11 and ch. 18 use; Laptop: all in seconds. Counting the table takes about 1 s in pure Python; keep the vocabulary small in the printed steps
- **Staged failures.** wrong: list addition concatenates; wrong: the dot product favours frequent words; wrong: nan from a zero vector, silently ranked; crashes: mismatched lengths in a dot product, with the real message
- **Figures.** schematic: two arrows, the angle, the projection; chart: norm against word frequency, log axes; chart: histogram of random cosines at d = 10 and d = 1000, with bars on bin centres
- **Data.** data/language-models/one_course_sample.txt, read only. Compute counts at run time, or commit a small derived table in data/mathematics/ if the run is slow.
- **Weekend problem.** Nearly orthogonal: from the expected value and variance of a random cosine to a usable rule. Named result: the 1/sqrt(d) rule, the standard deviation of a random cosine at d = 768, and how far above it a real match must be to mean anything. Expectation and variance are not yet taught, so the parts measure and count rather than prove; ch. 17's exercises return to the proof.
- **Facts to verify.** None external. The Cauchy--Schwarz attribution needs no date. No claim about any production embedding size unless in a dated box with a row

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

(No external facts: no rows.)

## What the experiments changed

- Brief's trial neighbours (energy gives kinetic, potential, gravitational; star gives faint, light, orbit) were not reproduced. Their settings were not recorded. With a window of 2 and the commonest words kept as contexts, neighbours follow grammar (the: a, each, an). Dropping the 50 commonest contexts (a design choice stated in print, with the other case as exercise 5) gives acid: acids, sugars, chain, codons, sequence; energy: corrosion, gravitational, mixed, neighbours, total; star: units of measure; water: and, the, it. The hook therefore uses acid, and the good and bad queries are both printed.
- Dropping those contexts leaves two real zero rows (develops, cdk), so the zero-vector failure is real and not planted. `np.argmax` returns a NaN's position: the nearest word to acid becomes develops. `argsort` hides it. That is sharper than the brief's "argsort quietly places it".
- Instrumented reason for the dot's failure: cos(acid, acids) 0.641 against cos(acid, the) 0.213, dot 144 against 1 314, norms 21.1 against 580.2.
- Raw distance (exercise 7) is not a disaster on acid: its neighbours are short rows, some of them sensible, and codons gets the zero vector in fourth place. The solution says so.

