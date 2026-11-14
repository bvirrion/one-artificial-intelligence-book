# 6. Project: An Extraction Service --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Five hundred messy shipping documents, generated with the mess real ones have: forwarded e-mails, scanned tables with misread characters, two dates in three formats. The service extracts eight fields into JSON, and no change reaches it unless the eval says the change is better.
- **Sections.** The goal and the acceptance test; Stage 1: data with labels; Stage 2: a baseline that is not a model; Stage 3: a model of our own; Stage 4: validation and repair; Stage 5: the eval and the gate; Stage 6: error analysis; What the service cannot do.
- **Defines.** field-level accuracy.
- **Uses (defined elsewhere).** F1 score, precision, recall (B2 ch. 9); group leakage (B2 ch. 10); output schema, schema validation, repair loop, semantic check (ch. 4); change gate, eval-driven development (ch. 5); Book 11's harness (B11 ch. 8); constrained decoding (B10 ch. 7); supervised fine-tuning (B9 ch. 2).
- **Listing arc.** s01_generate: the document generator: templates, noise, ambiguous dates; labels from the generator; train, dev, test by template family (new file); s02_baseline: regular expressions per field: per-field accuracy; s03_model: EXTRACTOR trained on the train families (cached run): per-field accuracy; s04_validate: schema and semantic checks; repair by re-asking with the error; s05_eval: the harness with per-field intervals, dev and test; s06_gate: three proposed changes; the gate accepts one and rejects two, with reasons; s07_errors: confusion by field and noise type; the ambiguous dates; s08_report: the service's acceptance report and its known failures
- **Staged failures.** wrong: test documents from the same templates as training: a score that drops on a new template family; wrong: 03/04/2026 read as 3 April and 4 March in the same run; the eval counts both as right because its normaliser does; crashes: a document longer than the model's window
- **Figures.** schematic: the service: generate, extract, validate, repair, gate; chart: per-field accuracy with intervals, baseline against model, dev and test; chart: errors by noise type
- **Lab components.** lab/fieldworld.py if ch. 25 and 28 reuse the generator (decided at the chapter's end)
- **Data.** EXTRACTOR (Book 16's own, cached CLI run); documents generated and seeded in the script, said so in print; no download
- **Weekend problem.** The invoice backlog: from per-field accuracies and a review cost to the named result, the share of documents that can skip human review at a target error rate, with its interval.
- **Facts to verify.** None beyond earlier ledgers; the document formats are invented and said so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Chow's rule: the reject option that minimises error for a given reject rate rejects when the largest posterior falls below a threshold, and the error rate follows from the reject function; IEEE Trans. Inf. Theory 16(1), 41--46, 1970 | C. K. Chow, "On optimum recognition error and reject tradeoff" | https://scilit.net/publications/658ce4ef3a82419c5e0f8499ced57d4f (doi 10.1109/TIT.1970.1054406) | 2026-11-13 | abstract and bibliographic record read: optimum rejection rule, general error-reject relation | weekend problem, Part III; solutions |
