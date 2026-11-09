# 17. Deploying a Model --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A new version passes every test, and we roll it out. Latency is fine, the error rate is zero, and answers are worse, because the new weights went out with last month's tokeniser. A rollout has to check what its own dashboards can't see.
- **Sections.** What gets shipped; All at once; A rolling update; Canaries; Stopping and rolling back; Old versions that must stay; Across clouds.
- **Defines.** rolling update; canary rollout; version rollback; blue-green deployment; version skew; version pinning; release artefact.
- **Uses (defined elsewhere).** fingerprint (B8 ch. 14); swapped merges (B5 ch. 3); model pool, session affinity, cold start (ch. 14); serving engine (ch. 16); lab.engine_ctl (ch. 16); A/B test, power, sample-ratio mismatch (B15 ch. 22, forward); model registry, shadow deployment (B15 ch. 5, forward); model card (B6 ch. 17); behaviour drift between versions (B9 ch. 28).
- **Listing arc.** s01_artefact: a release as one manifest: weights digest, tokeniser digest, config, engine commit, fingerprints; written as JSON; s02_skew: new weights, old merges: the headline failure: latency unchanged, loss jump measured; s03_manifest_check: the engine refuses a mismatch: crash at load, with the real message; the mutant test; s04_all_at_once.sh: swap on two workers at once: requests lost across the swap, counted (MEASURED); s05_rolling.sh: drain, swap, ready, next: nothing lost (MEASURED); s06_canary.sh: 10% of traffic to v2 through the router: metric per version (MEASURED); s07_bad_canary: v2 is the off-by-one worker: every system metric equal; a quality probe with a fixed prompt set catches it; s08_small_sample: canary too short: a 10% regression undetected, by simulation: how many requests a stated detection needs; pointer to Book 15 ch. 22; s09_rollback.sh: automatic rollback on a trigger; time from bad to restored (MEASURED); s10_sessions: session pinned to its version: mid-conversation version change, KV cache cannot move across versions; the tokens differ; s11_old_versions: keeping old versions alive: memory and machine cost; a cost per version per month by formula, with an honest retirement rule; s12_clouds: a dated box of documented hardware and quota differences across named clouds, with what it forces on an artefact
- **Staged failures.** wrong: new weights with old tokeniser: latency and errors unchanged, quality collapses: only an artefact check or a quality probe sees it; wrong: canary compared on latency only: a broken model looks healthy; crashes: a manifest mismatch at load, as designed: the failure we want; wrong: sampling noise read as a regression, or the reverse: too few requests; run the same version against itself first
- **Figures.** schematic: rolling and canary traffic over time; chart: per-version metrics during the bad canary; chart: detection probability against duration and share; schematic: the release manifest
- **Lab components.** none: chapter code on lab.engine_ctl
- **Data.** BASE, SMALL, LATENCY; a fixed prompt set from the corpus
- **Weekend problem.** A rollout plan: from traffic, a quality probe and regression size to the named result, the canary's share and duration that detects it at a stated false-alarm rate. Interview angles: what must be versioned together, canary metrics for a language model, retiring an old model.
- **Facts to verify.** Google SRE Workbook, 'Canarying Releases' (public); dated: named clouds' documented GPU types, quotas, regions, deprecation policies (each a row, equal standard); dated: documented model deprecation timelines of named providers; Kubernetes rolling update docs if referenced

## Deviations from the brief

- Steps s04-s07 and s09 are Python files (`.py`), not shell scripts: each starts its engines through `lab.engine_ctl.Engine`, which stops them by exact pid.
- `begin` waits `LOAD = 2.0` s before it starts an engine, a stand-in for a large model's load time, said in the code and the prose: the engine itself starts in a fraction of a second, so without it an all-at-once swap lost 3 requests (first capture) and the load was invisible.
- The canary's dashboard prints TTFT p50/p99 and the median whole answer; ITL was dropped: SMALL's 24 tokens reach the client in one or two reads, and a median ITL of 0.000 ms read as a bug.
- The bad canary chart (`bench_canary.py`) plots the good and the broken canary's runs side by side, each version's median TTFT per 2 s window; the brief's "per-version metrics during the bad canary" alone would compare SMALL with BASE, whose latencies differ by model size.
- No step s12: the clouds are a dated box with prose on what each fact forces on an artefact. The release manifest is printed as JSON (Output s01) instead of the brief's manifest schematic; the remaining schematic is the rolling and canary timeline.
- s10 shows the session's cache across versions on the engine's own `stats()`: 1 of 2 prompt blocks on v1 (only prompt blocks are registered, so the second turn's reply is not cached), 0 on v2.
- The s08 simulation uses a quality pass rate of 80 % and a drop of a tenth; the prose says plainly that the rates are assumed.
- Printed code is kept at 94 characters or fewer (finding of ch. 16).

## Measured exercise runs (2026-11-07, laptop, other agents running)

```
== ex7_blue_green
  8.3 s  green ready, every new request to it
  8.8 s  blue stopped
484 requests: lost 0; served by v1 175, by v2 309; four engines held for 2.5 s
== ex8_rollback_by_routing
== reload v1
  4.6 s  engine 1 serves v2
  4.7 s  probe of engine 1, v2: NOT as released
  4.7 s  engine 1 gets no new requests
  5.2 s  engine 1 stopped
  7.3 s  engine 1 serves v1
  7.3 s  rolled back 2.6 s after the canary began
484 requests: served 484, lost 0 (0 could not connect, 0 cut mid-answer)
requests the broken canary answered: 0
== by routing
  4.6 s  engine 1 serves v2
  4.7 s  probe of engine 1, v2: NOT as released
  4.7 s  no request to the canary 0.13 s after it began
484 requests: served 484, lost 0 (0 could not connect, 0 cut mid-answer)
requests the broken canary answered: 1
```

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Canarying is a partial and time-limited deployment of a change in a service and its evaluation; the canary is compared with the control, the rest of the service; a canary should be sizeable and long enough to be representative; metrics broken down by canary and control; before/after comparisons are risky; run one canary at a time; worked example: a 5 % canary with a 20 % error rate gives a 1 % overall error rate, a 30-minute canary | Google, The Site Reliability Workbook, ch. 16, Canarying Releases | https://sre.google/workbook/canarying-releases/ | 2026-11-07 | read: definition, population and duration, canary against control, metrics | sec. Canaries |
| F2 | Kubernetes Deployment RollingUpdate: maxUnavailable, the most Pods unavailable during the update, default 25 %; maxSurge, the most Pods above the desired number, default 25 %; Recreate kills all existing Pods before new ones are created; revisionHistoryLimit keeps 10 old ReplicaSets for rollback by default | Kubernetes documentation, Deployments | https://kubernetes.io/docs/concepts/workloads/controllers/deployment/ | 2026-11-07 | read: Strategy, Revision History Limit | dat:inf:deploying-a-model:rollout |
| F3 | Anthropic's model lifecycle: active, legacy, deprecated, retired; at least 60 days' notice before retirement for publicly released models; a commitment to long-term preservation of model weights | Anthropic, Claude documentation, Model deprecations | https://platform.claude.com/docs/en/about-claude/model-deprecations | 2026-11-07 | read: overview, notifications, mitigations | dat:inf:deploying-a-model:retire |
| F4 | OpenAI's deprecation notice: at least 6 months for generally available models, at least 3 months for specialised variants, possibly as little as 2 weeks for preview models; legacy means no more updates; shutdown means no longer accessible | OpenAI API documentation, Deprecations | https://developers.openai.com/api/docs/deprecations | 2026-11-07 | read: notice periods, terms | dat:inf:deploying-a-model:retire |
| F5 | AWS EC2: p5.48xlarge has 8 NVIDIA H100 GPUs with 640 GiB of GPU memory and 192 vCPUs; p4d.24xlarge 8 A100 with 320 GiB; the On-Demand quota Running On-Demand P instances, counted in vCPUs, defaults to 0 and is adjustable | AWS documentation, Specifications for Amazon EC2 accelerated computing instances; Amazon EC2 instance type quotas | https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html | 2026-11-07 | read: P4d and P5 rows; https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html On-Demand quota table | dat:inf:deploying-a-model:clouds |
| F6 | Google Cloud: the availability of GPU models varies by region and zone; A3 High (H100) machines are listed in some zones only (for example us-central1-a, -b, -c, europe-west4-b), some with limited capacity that needs the account team | Google Cloud documentation, GPU regions and zones | https://docs.cloud.google.com/compute/docs/gpus/gpu-regions-zones | 2026-11-07 | read: the availability statement and the A3 High rows | dat:inf:deploying-a-model:clouds |
