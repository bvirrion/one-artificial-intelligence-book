# 20. Designing Multimodal Products --- brief and source ledger

## Brief

- **Kind.** questions: 8, 12 pp
- **Hook.** Long worked prompts on products that see, speak or draw: a voice assistant on a latency budget, image generation and visual search services, and video understanding or generation.
- **Sections.** Voice: a real-time voice assistant, a transcription service, a voice agent for calls (3); Images: a text-to-image service, visual search over a catalogue, document understanding (3); Video: a video understanding pipeline, a short-clip generation service (2).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B13.17; B13.21; B13.22; B13.23; B13.25; B13.26; B12.21; B12.24; B12.25; B10.21.
- **Listing arc.** stars 0/0/2/6; tags applied, inference, research; frontier lab, big tech, applied AI; keep clear of the interviewq boxes, exercises and weekend problems of B13.17-28 and B12.21-26; Book 20 (interviews-1) ch. 26
- **Data.** l; a; t; e; n; c; y;  ; b; u; d; g; e; t; s;  ; p; e; r;  ; s; t; a; g; e;  ; a; n; d;  ; c; o; m; p; u; t; e;  ; p; e; r;  ; r; e; q; u; e; s; t;  ; c; o; m; p; u; t; e; d;  ; b; y;  ; a;  ; t; e; s; t; e; d;  ; s; c; r; i; p; t
- **Facts to verify.** none expected

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No real product, firm, price, model or published system is cited. Every input to the eight worked answers (audio volumes, real-time factors, network round trips, car hardware, call volumes, per-step FLOPs of image and video models, catalogue sizes, token prices) is stated as an assumption by the interviewer in round 1 of each answer. Every number is recomputed in `code/interviews-2/20-design-multimodal/tests/test_solutions.py` from `python/iv_design_multimodal.py` (capacity, roofline decode on a car processor, an Erlang B line count, generation compute per image and per clip, index sizes, extraction cost and video indexing cost). The practices described (windowed batch transcription with diarisation, on-device fallback, tool-only actions with read-back for voice agents, prompt and output classifiers with provenance metadata, crop-then-embed visual search with product quantisation, arithmetic validation of invoices, on-demand captioning of shots, few-step distillation) are standard and recall the owner chapters of Books 12 and 13; no claim depends on a firm's practice. No firm is named.
