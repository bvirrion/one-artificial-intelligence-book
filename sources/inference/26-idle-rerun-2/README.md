# Chapter 26, a second capture on the idle laptop (2026-11-08, 20:12–20:44)

`tools/check_outputs.py inference/26` reran the chapter with nothing else running, an hour after the capture
the chapter prints (13:07–13:38). The saved runs of that rerun are here (`s07`, `s08`, `s09`, `s13`), with the
report `s14` prints from them. The decision is the same, design A, and so are the large differences. Two
verdicts that sit at the edge of their floor flipped.

| | Printed capture | This rerun |
|---|---|---|
| Floors (goodput, TTFT p50, p99, ITL p50, compute) | 0.0, 5.6, 4.7, 3.4, 5.0 % | 0.0, 8.2, 6.1, 3.6, 3.1 % |
| B against A, goodput | +0.0 %, no difference | +0.0 %, no difference |
| B against A, TTFT p50 | −18.1 % [−20.6, −15.8], lower | −10.3 % [−15.4, −5.2], lower |
| B against A, TTFT p99 | −21.1 % [−24.6, −17.7], lower | −13.4 % [−15.8, −10.7], lower |
| B against A, ITL p50 | +1.0 % [−0.5, +2.4], no difference | **+8.2 % [+4.5, +13.8], higher** |
| B against A, compute | −16.3 % [−18.2, −15.1], lower | −13.6 % [−16.2, −9.4], lower |
| Load 5.7, B − A goodput | +0.05 [+0.05, +0.05] | +0.07 [+0.05, +0.10] |
| 15 % mutant, compute | +15.7 % [+12.0, +18.2], higher | +15.3 % [+14.0, +16.3], higher |
| 3 % mutant, compute | +3.3 % [+2.0, +4.5], no difference | **+3.9 % [+3.1, +4.5], higher** |
| 3 % mutant, ITL p50 | +4.6 %, higher | +3.5 %, no difference |
| Decision | A | A |

So `make reproduce` stays red on this chapter's `s08`, `s10`, `s13` and `s14` even on an idle machine: their
verdict words were not masked. User ruling, 2026-11-08: the chapter's report now describes this capture, `tests/test_prose_numbers.py::test_second_idle_capture` checks its numbers from the files here, and the four steps are marked `verdicts` in `steps/MEASURED.txt`, so `check_outputs` masks their borderline verdict words.
