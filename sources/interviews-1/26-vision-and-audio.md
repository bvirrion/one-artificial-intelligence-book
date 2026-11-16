# 26. Vision and Audio --- brief and source ledger

## Brief

- **Kind.** questions: 15, 9 pp
- **Hook.** Vision and audio fundamentals: IoU and non-maximum suppression, patch counts in a vision transformer, CLIP's contrastive matrix, and spectrograms, the mel scale and vocoders. Written last, after Books 13 and 14.
- **Sections.** Detection: IoU by hand, non-maximum suppression, anchors, mean average precision (4); Vision transformers: patches, sequence length, parameter counts, data hunger (3); CLIP: the contrastive matrix, temperature, zero-shot classification (3); Audio: sampling and aliasing, frames and hops, the mel scale, phase, vocoders (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B13.7; B13.8; B13.9; B13.10; B13.20; B13.21; B14.2; B14.3.
- **Listing arc.** stars 4/6/4/1; tags research, applied, MLE; big tech, applied AI; keep clear of the interviewq boxes of Books 13 and 14's chapters, read once they have landed
- **Data.** exact IoU, NMS and frame counts; a seeded synthetic tone through an STFT
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is derived in the answer and asserted in
`code/interviews-1/26-vision-and-audio/tests/test_solutions.py`: IoU of boxes, greedy non-maximum suppression and
average precision computed on the stated boxes and rankings, the zero-shot softmax and a constructed prompt average,
ViT token and parameter counts, the anchor offset bound, aliasing checked on a sampled tone, STFT frame and bin counts,
mel filter edges from the formula the stem gives (the scale's constants are stated in the question, not claimed as a
standard), quantisation noise checked on a rounded sine, exact overlap-add reconstruction of a seeded signal, the
duplicate-caption floor on a small constructed batch, and the four frequency estimates on a seeded noisy tone. No
paper, model or published result is cited. Written before Books 13 and 14 landed (7 of 30 and 3 of 28 chapters
existed): the questions avoid the boxes and exercises of vrs ch. 2-3 that existed and the interview angles and staged
failures in the briefs of gii ch. 7-10, 20-21; the box and originality checks must be rerun once those books are
written.
