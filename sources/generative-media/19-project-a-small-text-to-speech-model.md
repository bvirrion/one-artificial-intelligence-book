# 19. Project: A Small Text-to-Speech Model --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Type a sentence of the invented language and hear speaker 3 say it, through a model you trained from an empty file and the vocoder of chapter 11, and prove with our recogniser that it said what you typed.
- **Sections.** The acceptance bar; Text front end; Acoustic model; Joining the vocoder; The cached run; Acceptance; A planted bug; What it cannot do; The GPU tier.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** everything of ch. 7-18; acceptance suite (B9 ch. 5); golden set, regression suite (B11 ch. 9); reproducible run (B6 ch. 17).
- **Listing arc.** s01_spec: acceptance bar: recogniser WER on synthesised held-out sentences, speaker-verification score against the target speaker, per-band variance ratio, real-time factor; s02_frontend: G2P with the spelling rules, durations from ch. 12's forced aligner; s03_model: multi-speaker duration-based acoustic model with speaker embedding (lab.tts parts); s04_run: cached training run (CLI first); s05_join: acoustic model + frozen ch. 11 vocoder: end-to-end WAV; s06_accept: acceptance table; s07_bug: planted bug: phoneme ids shifted by one between front end and model after a vocabulary change: fluent output of the wrong sounds; s08_bug_test: a test of the vocabulary contract (round trip text -> ids -> recogniser); s09_limits: unseen words with rare spellings, very long sentences, a question rise, an unseen speaker; s10_real_row: if a licensed single-speaker dataset is approved, the same pipeline on it (one speaker), else 'not run' and the GPU-tier estimate only
- **Staged failures.** wrong: an id table changed on one side only: the model speaks fluently and says the wrong thing; wrong: the acoustic model trained with one mel convention, the vocoder with another: muffled output
- **Figures.** spectrogram image: generated original and synthesised sentence; chart: acceptance measures by speaker; chart: training curves of the acoustic model; schematic: the whole TTS pipeline
- **Lab components.** none new: lab.tts, lab.vocoder, lab.asr
- **Data.** lab.speech: generated formant speech of an invented language, six synthetic speakers, 16 kHz, exact alignments, seeded; no download, no real voice
- **Weekend problem.** The acceptance sheet and the named result, the WER of our recogniser on our synthesiser's held-out sentences, against its WER on the generated originals. Interview angles: how you test a TTS system end to end; why WER of an ASR model on TTS output is a weak judge.
- **Facts to verify.** dated: published TTS evaluation practice (MOS, its critique), from a paper; not reproduced

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | A. Kirkland, S. Mehta, H. Lameris, G. E. Henter, É. Székely, J. Gustafson, "Stuck in the MOS pit: A critical analysis of MOS test methodology in TTS evaluation", 12th ISCA Speech Synthesis Workshop (SSW 2023), pp. 41-47, doi:10.21437/SSW.2023-7: a survey of Interspeech 2021, SSW 2021 and Interspeech 2022 papers that report a MOS test finds "most authors do not report scale labels, increments, or instructions to participants"; in the authors' own listening tests, changing the scale increment and the instructions on the same stimuli "affected MOS for some systems"; quality MOS and naturalness MOS of natural speech differ | paper | https://www.isca-archive.org/ssw_2023/kirkland23_ssw.html | 2026-11-15 | abstract (ISCA archive page) | dat:gii:project-a-small-text-to-speech-model:mos |
| F2 | LJ Speech 1.1: "This dataset is in the public domain in the US (and most likely other countries as well)"; one reader, 13,100 clips; the chapter reads only the derived cache of chapter 11 (548 clips, 59.9 min, 16 kHz) | K. Ito, The LJ Speech Dataset, dataset page | https://keithito.com/LJ-Speech-Dataset/ | 2026-11-15 | HTML text; the cache made by ch. 11's derive/fetch_ljspeech.py, see data/generative-media/LICENSES.md | s11; sec. Recorded speech |
