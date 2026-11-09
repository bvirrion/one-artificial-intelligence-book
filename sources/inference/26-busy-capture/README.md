# Chapter 26: the first capture, on a busy laptop

These are the outputs of chapter 26's steps as first captured, 2026-11-07, while the laptop ran other book
writers' jobs. On 2026-11-08 the chapter was recaptured with nothing else running (`tools/capture_output.py
code/inference/26-project-compare-two-serving-designs --measured`), and its prose was rewritten from that capture.
The report section's last paragraph compares the two; its claims about this capture rest on these files:

- A refused requests at the trace's load: `s03_design_a.txt` (refused 4), `s04_design_b.txt` (5).
- One pair put B a fifth ahead in goodput: `s04_design_b.txt` (+21.9%).
- The floors of the first token and the gaps were three to nine times wider: `s07_a_vs_a.txt`
  (26.7, 14.6, 29.4% against 5.6, 4.7, 3.4% on the idle laptop).
- The sweep found B behind at the middle load: `s09_load_sweep.txt` (4.2 requests/s, B - A -0.23, B refused 8).
- The planted 3% slowdown was reported at more than twice its size: `s13_mutant.txt` (compute +7.4%).
- Well under half the speed: design A's workers computed 50.8 s here (`s03_design_a.txt`) against 20.6 s idle.
- The rule chose A: `s14_report.txt`.

These files are a record, not outputs: no tool reads or checks them.
