# 17. Convolutions and Recurrent Networks --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Convolutions and recurrences by count and by gradient: output shapes, parameters and receptive fields, residual connections, and what happens to gradients through time.
- **Sections.** Convolution shapes and counts: padding, stride, dilation, depthwise, FLOPs (6); Receptive fields: stacked and dilated layers, effective against nominal (4); Residual networks: identity paths, degradation, what a skip does to the gradient (4); Recurrent networks: gradients through time, LSTM gates, clipping, truncated backprop (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.16; B3.17; B3.18; B3.21.
- **Listing arc.** stars 6/8/5/1; tags research, MLE, applied; any; keep clear of the interviewq boxes of B3.16-18
- **Data.** torch shape and parameter checks; a seeded RNN gradient-norm decay against sequence length
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in `code/interviews-1/17-cnns-and-rnns/tests/test_solutions.py`.
The library behaviour the answers state (PyTorch's LSTM and GRU keep two bias vectors per gate: 395,264 and 296,448
parameters for input 128 and hidden 256) is asserted there against torch 2.14, not ledgered.
