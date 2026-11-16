# 13. Backpropagation and Autodiff --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Backward passes by hand and the mechanics behind them: what reverse mode costs, what the autograd graph keeps, and the in-place, detach and accumulation traps.
- **Sections.** Backward passes by hand: a two-layer network, softmax with cross-entropy, a gate (8); Forward against reverse mode: costs in inputs and outputs, Jacobian-vector products (5); Autodiff mechanics: what is saved for backward, accumulation into .grad, no_grad and detach (6); Traps: in-place edits of saved tensors, leaf tensors, retain_graph, gradients of a mean of means (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.12; B1.13; B3.4; B3.5; B3.6.
- **Listing arc.** stars 7/11/6/1; tags research, MLE, pretraining, infra; any; keep clear of the interviewq boxes of B1.12-13 and B3.4-6
- **Data.** torch checks of every hand gradient; each trap run to its real error message (torch CPU)
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Some operations save intermediate results in the forward pass for the backward pass | PyTorch 2.14 docs, Autograd mechanics | https://docs.pytorch.org/docs/2.14/notes/autograd.html | 2026-11-15 | "Some operations need intermediary results to be saved during the forward pass in order to execute the backward pass." | answers 7, 12, 15, 16 |
| F2 | Every tensor keeps a version counter, incremented by in-place operations, used to detect stale saved tensors | Same page | https://docs.pytorch.org/docs/2.14/notes/autograd.html | 2026-11-15 | "Every tensor keeps a version counter, that is incremented every time it is marked dirty in any operation." | answer 16 |
| F3 | Only leaf tensors that require grad accumulate into .grad; tensors that retain_grad also get .grad | Same page | https://docs.pytorch.org/docs/2.14/notes/autograd.html | 2026-11-15 | "only leaf tensors with requires_grad=True will have gradients accumulated into their .grad fields"; "the .grad field is updated for Tensors that retain_grad" | answers 5, 14, 17 |
| F4 | In no-grad mode, computations behave as if no input requires grad | Same page | https://docs.pytorch.org/docs/2.14/notes/autograd.html | 2026-11-15 | "Computations in no-grad mode behave as if none of the inputs require grad." | answers 14, 17 |
| F5 | A second backward pass through a freed graph errors unless retain_graph=True | Same page | https://docs.pytorch.org/docs/2.14/notes/autograd.html | 2026-11-15 | "Autograd will error out to the user similar to what call backward() twice with out retain_graph=True" | answer 15 |

Every error message and warning quoted or paraphrased in the answers (14, 15, 16, 17, 21) is the text that torch 2.14.0+cpu prints, asserted by `pytest.raises(..., match=...)` or a warning check in `code/interviews-1/13-backprop-and-autodiff/tests/test_solutions.py`; which tensors each operation saves (answers 12 and 16) is measured there with `saved_tensors_hooks`. Everything else is mathematics, recomputed in the same file.

- near-ok iq:iv1:backprop-and-autodiff:3 iq:mth:the-chain-rule-on-graphs:1: the lesson box asks for one gradient of a composite graph; this asks for the local rule of three separate gates, including a quotient, and what each pattern means in a network.
- near-ok iq:iv1:backprop-and-autodiff:8 iq:mth:the-chain-rule-on-graphs:1: a full forward and backward pass through a two-layer ReLU network with matrix weights, not a scalar graph.
