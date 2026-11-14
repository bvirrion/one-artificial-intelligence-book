# 22. Reliability for Agents --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A payment tool times out, the agent retries, and the customer is charged twice: the first call had worked. A two-hundred-step run dies at step 140 and starts again from step 1. Reliability for agents is the old reliability of services, applied to calls that change the world.
- **Sections.** Calls that change the world; Retries and side effects; Resuming a long run; Tracing a run; Replaying a run.
- **Defines.** side effect; run state; agent trace; deterministic replay.
- **Uses (defined elsewhere).** retry budget, retry storm (B10 ch. 18); idempotency key (B10 ch. 19); exponential backoff (B8 ch. 13); span, distributed trace, structured log (B8 ch. 19); checkpoint, atomic replacement, complete training state (B6 ch. 13); model client, retryable error (ch. 1); agent loop, transcript (ch. 13); progress file (ch. 16).
- **Listing arc.** s01_effects: a stand-in payment and mail service with a log of effects; tools that call it (new file); s02_timeout: a call that succeeds and then times out; the retry charges twice; s03_key: an idempotency key per intended effect (Book 10 ch. 19 recalled): one charge; s04_key_wrong: a key made from the attempt instead of the intent: two charges again; s05_state: the run state of an agent: transcript, effects done, budget used, random state; s06_resume: kill at step 140 of 200 and resume from the saved state; what is redone; s07_trace: spans per step, model call and tool call; the slow step found; s08_replay: replay a run from its recorded responses (lab.llm.ReplayBackend): same transcript; s09_divergence: a clock read in a tool: the replay diverges; inject the clock
- **Staged failures.** wrong: a retried side effect: charged twice; wrong: an idempotency key built per attempt; wrong: a replay that diverges because a tool read the clock
- **Figures.** schematic: intent, key, attempts, effect; chart: a trace of a 200-step run as a timeline
- **Data.** stand-in services generated and seeded in the script, said so in print; no download; REPLAY files of our own runs
- **Weekend problem.** The 3 a.m. resume: step failure rates, save cost and effect costs to the named result, the save interval and the expected duplicate effects per thousand runs with and without keys.
- **Facts to verify.** Stripe API documentation on idempotent requests, if not already in Book 10 ch. 19's ledger (dated); OpenTelemetry semantic conventions for generative AI spans (opentelemetry.io), dated, if quoted

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Stripe API reference, "Idempotent requests": idempotency "for safely retrying requests without accidentally performing the same operation twice"; header `Idempotency-Key`; for API v1 Stripe saves the status code and body of the first request made with a key after endpoint execution begins, and retries with the same key return the saved response, including 500 errors; suggests V4 UUIDs or another random string with enough entropy; keys up to 255 characters; keys may be removed once at least 24 hours old, and a reused key after pruning makes a new request; incoming parameters compared with the original's, error if not the same; all POST requests accept keys; GET and DELETE idempotent by definition | Stripe documentation | https://docs.stripe.com/api/idempotent_requests | 2026-11-14 | read | dat:ag:reliability-for-agents:stripe; omsources |
