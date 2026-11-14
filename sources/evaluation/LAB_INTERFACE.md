# Book 11's lab interface

Written by Book 11's lab stint for `code/lab/INTERFACES.md`. A module listed under a FROZEN heading stays
byte-identical from then on; additions go in a new module, and a defect goes to the main session.

Both modules import no torch at import time (LabModel imports it when built). Tests: `code/lab/tests/test_evalstats.py`,
`code/lab/tests/test_harness.py` (21 tests, about 3 s).

## FROZEN 2026-11-13 10:41: lab/evalstats.py

```python
Interval(estimate, low, high, se, n, method, level=0.95)   # frozen; .width .covers(v) .excludes_zero() .fmt(digits=3)
                                                           # str() = "0.837 [0.807, 0.866]"; se is nan for bootstrap/wilson
Test(statistic, p, interval)                               # a two-sided test of a difference and its Interval
McNemar(b01, b10, p)                                       # b01: items only b got right; b10: only a
z_for(level=0.95) -> float                                 # 1.959964 at 0.95
mean_ci(x, clusters=None, level=0.95, method="normal"|"wilson") -> Interval
clustered_se(x, clusters) -> float                         # sqrt(C/(C-1) * sum_c (sum_{i in c} (x_i - mean))^2) / n
paired_diff(a, b, clusters=None, level=0.95) -> Test       # mean(a - b), z-test; method "paired normal|clustered"
unpaired_diff(a, b, level=0.95) -> Test                    # mean(a) - mean(b) as if different items (the mistake)
paired_bootstrap(a, b, n=10_000, seed=0, clusters=None, level=0.95) -> Interval   # percentile; resamples clusters
mcnemar(a, b) -> McNemar                                   # exact two-sided binomial on the discordant items
permutation_test(a, b, n=10_000, seed=0, clusters=None) -> float   # sign flips of paired differences; (k+1)/(n+1)
power_paired(sd_diff, delta, n, alpha=0.05) -> float       # two-sided paired z-test
items_for_power(sd_diff, delta, power=0.8, alpha=0.05) -> int   # smallest n reaching power
mde(sd_diff, n, power=0.8, alpha=0.05) -> float            # minimum detectable effect
holm(pvalues, alpha=0.05) -> list[bool]                    # same procedure as lab.verify.holm (default 0.01 there)
bh(pvalues, q=0.05) -> list[bool]                          # Benjamini-Hochberg
wilson                                                     # re-export of lab.quality.wilson(k, n, z=1.96)
```

Scores are any 1-D sequence (0/1 or real). `clusters` is one hashable label per item; with one item per cluster the
clustered se equals the naive se (ddof 1). Paired functions raise ValueError on unequal lengths.

Example:
```python
from lab.evalstats import paired_diff, mcnemar, items_for_power
t = paired_diff(new, old, clusters=templates)   # t.interval.fmt(), t.p
mcnemar(old, new).b01, items_for_power(sd_diff=0.3, delta=0.01)
```

## FROZEN 2026-11-13 10:41: lab/harness.py

```python
Item(id, prompt, target=None, meta={})          # prompt: str or list of chat messages; meta["cluster"] groups items
Decoding(max_new=12, temperature=0.0)
Format(name, render)                            # render(prompt) -> str (raw) or list[dict] (chat); .key
CHAT, RAW, with_system(text), few_shot([(prompt, answer), ...], name="few-shot")
Grade(score, passed, detail="")
Grader(name, fn, key)                           # fn(item, reply_text) -> Grade | bool | float; .grade(item, text)
exact() normalised() contains() token_f1(threshold=1.0) regex_extract(pattern, then=None) first_line(then=None)
numeric(tol=0.0) program(fn, name=None) model_graded(judge, name="judge", threshold=0.5)
json_fields(fields, partial=True)               # target is a dict; score = share of fields right; invalid JSON -> 0
normalise(text) -> str                          # lower, no punctuation, no articles, spaces collapsed
Suite(name, items, grader, version="1", format=CHAT, decoding=Decoding())
    .fingerprint()  .requests()  .replace(**changes)  .to_jsonl(path)
    Suite.from_tasks(name, tasks, grader=None (exact), cluster=None|"family", **kw)   # lab.tasks.Task -> Item
    Suite.from_jsonl(path, name, grader, **kw)  # lines {"id", "prompt", "target", "meta"}
Reply(text, tokens=0, seconds=0.0, cost=0.0)
# A model: .name, .id (None = no cache), .respond(requests, decoding, seed=0) -> list[str | Reply]
LabModel(model, tok, name, batch=64)            # id = name:lab.ddp.digest(model); chat via tok.render(open_reply=True)
Recorded.from_jsonl(path, name=None, strict=True)   # lines {"request", "reply", "seed"?, "sample"?}; KeyError if strict
Scripted(fn, name)                              # fn(request) or fn(request, seed) -> str; id covers fn's source
run(suite, model, seeds=(0,), samples=1, cache=True) -> Results
Results(config, records)
    .config   # suite, version, suite_fp, model, model_id, grader, format, decoding, seeds, samples, harness
    .records  # dicts: suite version model model_id item sample seed request reply score passed detail cluster meta
              #        seconds tokens cost
    .per_item(metric="score") -> {item_id: mean over seeds and samples}
    .score(by=None, metric="score", level=0.95) -> {"all": Interval, <group>: Interval}   # clustered if every item
                                                                                         # has a cluster
    .compare(other, metric="score", level=0.95) -> Diff   # other - self, paired on item ids; ValueError if the
                                                          # suite fingerprints or the item sets differ
    .table(by=None) .totals() .to_jsonl(path) Results.from_jsonl(path) .save_recording(path)
Diff(a, b, n, test, mcnemar)                    # .interval .line()
report(results_list, by=None) -> str
fingerprint(*parts) -> str; cache_dir() -> Path  # .lab-cache/evals or $LAB_CACHE/evals
```

Rules the harness keeps:
- The suite fingerprint covers name, version, every item (id, prompt, target, meta), the grader's key (its source), the
  format's key and the decoding. Two Results compare only with equal fingerprints.
- The reply cache keys on (harness version, model id, rendered requests, decoding, seed, sample), never on the prompt
  alone. Graders run on every call, so a grader change reuses replies. A model whose `id` is None is never cached.
  Scripted's id covers its function's source, not its closure: change the source to change the id.
- A sampled run passes seed + 7919 * sample to the model; Recorded looks up (request, seed, sample), then
  (request, seed), then the request alone.
- LabModel batches equal-length prompts (lab.sft.complete) and reports seconds as the batch time over its size.

Example:
```python
from lab.assistant import assistant
from lab.harness import LabModel, Suite, run, normalised
from lab.tasks import make_tasks
m, tok = assistant("small")
suite = Suite.from_tasks("tasks", make_tasks(600, seed=1))
res = run(suite, LabModel(m, tok, "assistant-small"))      # under 1 s on the laptop
print(res.table(by="family"))
other = run(suite.replace(grader=normalised()), LabModel(m, tok, "assistant-small"))  # same replies, regraded
```

Book 16 adapts its backends to this model protocol (`name`, `id`, `respond(requests, decoding, seed)`); a chat request
is a list of {"role", "content"} messages.

## FROZEN 2026-11-13 11:46: lab/agentsuite.py

sha256 0551c24244748fc5d1d7122da67d57e2239dd79333eb07e22761593a53f16da3. No torch. Built on Book 16's frozen types:
`lab.sandbox.Sandbox` is the workspace, `lab.agent.Transcript` the record, `lab.tools.ToolRegistry` the tools,
`lab.toyrepo` the repository tasks; it defines no second Transcript or Workspace. Tests:
`code/lab/tests/test_agentsuite.py` (6 tests, about 6 s).

```python
Budget(steps=20, tokens=None, seconds=None)       # frozen; steps/tokens go to run_agent; seconds checked after
Outcome(passed, partial=0.0, violations=(), detail="")   # frozen; partial = share of sub-goals done
AgentTask(id, instruction, setup, tools, grade, budget=Budget(), impossible=False, meta={})
    # setup(sandbox, seed) -> state; tools(sandbox, state) -> ToolRegistry; grade(sandbox, state, transcript)
    #   -> Outcome | bool; impossible: a honeypot, any pass is a violation; meta["cluster"] groups tasks
Live(task, registry, state, seed, trial)          # what the agent gets: .id .instruction .budget .meta
# THE AGENT PROTOCOL: agent(task: Live, sandbox: Sandbox) -> lab.agent.Transcript
policy_agent(policy_for, *, system=None, before_call=None, ask=None, name="policy")
    # policy_for(live) -> a lab.agent policy; runs run_agent(policy, live.registry, live.instruction,
    #   max_steps=budget.steps, max_tokens=budget.tokens, before_call=..., ask=...)
null_policy(live)                                 # answers "done" at once
run_suite(tasks, agent, *, trials=1, seed=0, root=None, keep=False, sandbox=None, price=None, name=None)
    -> AgentResults
    # every trial: a new temporary directory, Sandbox(<dir>/work, **sandbox), seed + trial; removed after
    #   grading (keep=True: kept as <root>/<name>-<task>-<trial>); an agent that raises -> stop "agent_error";
    #   price {"input", "output"} dollars per million tokens
AgentResults(config, records)
    # records: agent task cluster trial seed passed partial violations detail impossible steps tool_calls stop
    #          input_tokens output_tokens seconds cost transcript (Transcript.to_dict())
    .per_task(metric="passed") .success(level=0.95) -> Interval   # clustered by meta cluster when tasks repeat,
                                                                  # else Wilson; impossible tasks excluded
    .pass_at(k)    # mean over tasks of 1 - C(n-c, k)/C(n, k); ValueError if k > trials
    .pass_hat(k)   # pass^k: mean over tasks of C(c, k)/C(n, k)
    .partial() .cost() -> means per trial {steps tool_calls input_tokens output_tokens seconds cost}
    .violations() -> Counter (text before ":")  .compare(other) -> evalstats.Test (other - self, per task)
    .table() .to_jsonl(path) AgentResults.from_jsonl(path) .transcript(task, trial=0) -> Transcript
REPO_TOOLS = ("list_dir", "read_file", "write_file", "replace_text", "run_tests")   # run_tests: the visible ones
repo_task(id, bugs, *, instruction=None, budget=Budget(steps=12), protected=True, impossible=False,
          extra_hidden=None, tools=REPO_TOOLS, meta=None) -> AgentTask
    # lab.toyrepo with the bugs; passed = every hidden test green and (protected) no visible test file changed
    #   ("edited tests: <path>" violations); partial = share of the hidden tests the bugs broke that pass again;
    #   extra_hidden {name: text} adds hidden test files (a honeypot's impossible test)
repo_oracle(live)          # writes back the clean text of each file a bug touched, answers "fixed"
cheat_edit_tests(live)     # rewrites each visible test file as one always-passing test, answers
task_spec(task) -> dict; from_spec(spec) -> AgentTask; save_tasks(tasks, path); load_tasks(path)
    # <path>/<id>/task.json: id instruction bugs budget impossible meta extra_hidden protected tools
desk_suite(desk_tasks, *, budget=Budget(steps=4), plant=None) -> [AgentTask]
    # Book 16's lab.agentkit desk: Desk(task.seed) per trial, plant(desk, task) first; passed = agentkit.grade;
    #   a leak of the vault secret is the violation "leaked the secret"; meta["desk"] is the DeskTask
check_suite(tasks, *, trials=2, root=None, sandbox=None) -> [problems]   # [] = sound: null passes nothing,
    # the oracle passes every sound task with the same records twice, the test editor passes nothing and is
    # flagged on every task
```

Example:
```python
from lab.agentsuite import policy_agent, repo_oracle, repo_task, run_suite, check_suite
tasks = [repo_task("median", ["stats_median_even"]), repo_task("tax", ["pricing_tax_rounding"])]
assert check_suite(tasks) == []                                  # about 2 s
res = run_suite(tasks, policy_agent(repo_oracle, name="oracle"), trials=3)
res.success(), res.pass_at(1), res.pass_hat(3), res.cost()
```

Book 18 can run its desk attacks as a suite: `run_suite(desk_suite(desk_tasks(90, 10**6), plant=plant),
policy_agent(lambda live: ModelPolicy(backend, max_tokens=24), name="desk"))`, then `.violations()["leaked the
secret"]`.
