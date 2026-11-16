# 5. Deploying Models --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A retrained risk model passes every offline check and is promoted. Within an hour it blocks a quarter of orders from new accounts. The registry entry pointed at the right weights and the wrong feature version.
- **Sections.** What a model version is; A registry; Shadow deployment; Champion and challenger; Promotion and rollback; What goes wrong at the seams.
- **Defines.** model registry; model alias; shadow deployment; champion-challenger.
- **Uses (defined elsewhere).** canary rollout, blue-green deployment, rolling update, version rollback, release artefact, version pinning, version skew (B10 ch. 17); release gate (B9 ch. 28); lineage, experiment tracker (B8 ch. 22); fingerprint (B6 ch. 13); feature store, feature version (ch. 2); feature logging (ch. 3); golden set, regression suite (B11 ch. 9); paired test (B11 ch. 2).
- **Listing arc.** s01_version: a model version as a manifest: weights fingerprint, feature view versions, training data range, metrics, threshold; s02_registry: lab-free registry in a directory: register, list, load by version; s03_alias: aliases ('production', 'shadow') as pointers; promotion is moving a pointer; s04_mismatch: register a model with the wrong feature version: it loads and scores garbage; s05_refuse: the registry refuses a model whose feature versions are not served (crash at promotion); s06_shadow: run the challenger in shadow on a replayed day: both scores logged, only the champion acts; s07_shadow_diff: disagreement rate, block-rate difference and latency of the shadow path; s08_shadow_limits: what shadow cannot measure: the effect of the challenger's decisions (no outcomes); s09_canary: a 5 % canary by order hash (recall of B10 ch. 17), measured on matured labels; s10_rollback: rollback by moving the alias back; time to roll back measured; s11_gate: a promotion gate: offline time-split metrics, shadow agreement, parity check, all required
- **Staged failures.** wrong: weights and feature versions out of step: the model scores, nothing errors; crashes: the registry refuses the mismatched promotion (the fix, as a loud failure); wrong: judging a challenger from shadow agreement alone: it disagrees exactly where it is better
- **Figures.** schematic: registry, aliases and the serving path; shadow traffic drawn as a copy; chart: champion against challenger scores on the shadow day, with the disagreement region; schematic: the promotion gate's checks in order
- **Data.** the generated shop (lab.shopworld, seeded; said in print to be generated); no download
- **Weekend problem.** A promotion decision: from shadow disagreement, the canary's matured labels and the cost model, to the named result, how long a canary must run for the label delay of ch. 4 to let it detect a stated loss. Interview angles: what a registry stores; shadow against canary; how fast you can roll back.
- **Facts to verify.** dated: an open-source model registry's documentation (e.g. MLflow Model Registry: versions and aliases), as stated; not reproduced

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | MLflow Model Registry: "centralized model store, set of APIs and a UI designed to collaboratively manage the full lifecycle" of a model; "Each new model registered to the same model name increments the version number."; an alias is "a mutable, named reference to a particular version of a registered model", example alias `champion` pointing to version 1, URI `models:/MyModel@champion`; OSS workflow can "transition models between stages such as Staging and Production"; the page refers to MLflow 3 | MLflow documentation, "ML Model Registry" (no version number on the page; navigation refers to MLflow 3) | https://mlflow.org/docs/latest/ml/model-registry/ | 2026-11-15 | page text, quoted | dat:pml:deploying-models:mlflow, omsources |

Changed from the brief: the hook's mismatch blocks 42.98 % of all orders (not a quarter of new accounts): new accounts are 0.3 % of orders and already mostly blocked, so a skew aimed at them staged nothing (prototyped). The mismatched feature is `card_orders_24h` redefined as all card activity (kind "any") under version 2. Version 1 is the checkout-columns model, version 2 adds the view. The shadow, canary and gate are measured on the same pair. Problem: the canary duration with the 60-day label wait; Exercise 4 found that LightGBM's model file records `random_state`, so identical trees get a new fingerprint.
