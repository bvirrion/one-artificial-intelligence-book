# R6 findings (chapters 16–20)
Read: ch. 16 whole, then 44 of 44 questions, in the shuffled order. All 44 tests of ch. 17–20 pass
(`pytest code/interviews-2/1[7-9]-* code/interviews-2/20-*`: 44 passed). Each finding below was re-derived by hand
or with scripts in my scratch directory. A green test only shows that the text matches the script's defaults; it
does not show that the defaults are sound.

## iq:iv2:design-multimodal:8  [severity: wrong]
Where: answer paragraph 1 (Round 1), and so the summary, round 3 and the cost and fleet figures
Claim: "Each step is assumed to cost 0.4\,PFLOPs; ... 100 accelerator-seconds ... about 5.6 cents; ... 231 accelerators"
Problem: The answer works out the clip's size itself, 108 000 latent tokens, and then assumes a step cost that no model
with full attention over those tokens can reach. A forward pass spends 4·n²·d FLOPs per layer on attention alone
(QKᵀ and AV): 4 × (1.08e5)² = 4.67e10 × d per layer. For the whole step to cost 0.4 PFLOPs, layers × width must be
at most 8 600 (for example 28 layers of width 306). The smallest real DiT shape, 28 layers × 1 152 (about 0.7 B
parameters), already costs 1.5 PF of attention plus 0.15 PF of linear layers, 1.66 PF a step. A 2 B model
(30 × 2 048) costs about 3.3 PF a step, and the 13–14 B video models of 2025 cost 10–12 PF.
Script: `att = 4*n*n*d*L; lin = 2*N*n` gives 1.66, 2.43 and 12.6 PF for (28,1152,0.7B), (30,1536,1.3B) and
(40,5120,14B). So the cost per clip, the fleet and the latency are understated by at least 4 times, more likely 10 to
30 times. The candidate has the token count on the page, and an interviewer would check it against the step cost.
Fix: Take the step cost from a stated model, e.g. "a 2 B DiT, 30 layers of width 2 048: linear 2 × 2e9 × 1.08e5 =
0.43 PF, attention 2.87 PF, about 3.3 PF a step". Then a clip is 50 × 2 × 3.3 = 330 PF, 825 accelerator-seconds,
about 46 cents, and 200 000 clips a day keep about 1 900 accelerators busy. Alternatively, keep 0.4 PF and say what
makes it possible (windowed or sparse attention, fewer tokens) and show that it is consistent. Then redo the
latency (about 100 s on a group of 8, not 12.5 s) and the weak-answer line.

## iq:iv2:design-llm-systems:2  [severity: wrong]
Where: answer paragraph 1 (Round 1), and the summary and weak answer that depend on it
Claim: "84\,GB of free memory holds 262 sequences, still at 11.3\,ms per step, 23\,100 tokens per second, 4.1 times more"
Problem: A decode step reads the whole KV cache as well as the weights. The answer has just filled 84 GB with cache,
so each accelerator reads 34 GB of weights plus 42 GB of cache every step: 76 GB / 3 TB/s = 25 ms, not 11.3 ms. The
interactive batch of 64 also reads 64 × 2 000 × 160 kB / 2 = 10 GB of cache per accelerator, 14.8 ms. The batch
gain is therefore about 10 400 against 4 350 tokens/s, 2.4 times, not 4.1 (about 2.8 times at a mean context of
1 100 tokens). The function `batch_api` takes `step = max(weights/BW, compute)` and leaves the cache out. Ch. 16's
own table says that rule holds "at small batch". A second point: the day's demand is 76 h of prefill against 5 h of
decode, and prefill is compute-bound, so a larger decode batch saves almost nothing on this workload. The half price
is paid for by using idle capacity, not by "the factor of four". The summary ("Larger batches make a batch token
cost about a quarter") and the weak answer ("losing the factor of four that pays for the discount") are therefore
wrong twice over.
Fix: Step time = (weights + batch × context × cache per token) per accelerator / bandwidth, giving about 25 ms and
10 000 tokens/s for batch work against about 4 400 interactively, about 2.4 times for decode tokens. Then say that on
this input-heavy demand the discount is paid for by the idle hours, and that larger batches help only the output
tokens. The same omission affects `eval_group` in iq:iv2:design-llm-systems:12 (below).

## iq:iv2:design-classic-ml:9  [severity: wrong]
Where: answer paragraph 1 (the interviewer's assumption) against the simulation behind every number
Claim: "it rises from a night low of 0.4 times the hourly average to 1.6 times at 8 in the evening ... spends its 10\,000 dollars by about 4:30 a.m."
Problem: The profile in `profile()` is a 24-hour cosine with its peak at 20:00, so its low falls at 08:00, not at
night. Running it gives [1.23 1.08 0.92 0.77 0.63 0.52 0.45 0.41 0.41 ...]: the minimum is at hours 7–8, and
midnight carries 1.23 times the average traffic. The 4:30 a.m. run-out, the 2:15 p.m. run-out at 1 000 an hour, the
44 % evening share and the 34 %/43 % comparison all come from this profile, which contradicts its description. With
a real night low, an advertiser starting at midnight would spend far more slowly and would not run out at 4:30.
Fix: Either describe the profile that was simulated ("a morning low of 0.4 at 8 a.m., a peak of 1.6 at 8 p.m.;
midnight is above average"), or simulate an asymmetric profile with its low at about 4 a.m. and rerun all four
figures.

## iq:iv2:design-applied-systems:4  [severity: misleading]
Where: answer paragraph 1 (Round 1), and the summary
Claim: "If 35\,\% of attempts produce a proposal and 30\,\% are accepted, compute per accepted fix is $2.38/0.3$"
Problem: The sentence most naturally means that 30 % of proposals are accepted, i.e. 10.5 % of attempts. The
arithmetic instead takes 30 % of attempts, which means 86 % of proposals (0.30/0.35) are accepted. That is very high
for an agent's patches, and the "worth running" verdict depends on it. On the natural reading, compute per accepted
fix is 2.375/0.105 = 22.6 dollars and review is 8.33/0.30 = 27.8 dollars, 50.4 dollars in all against 33 saved: not
worth running, with 189 accepted fixes a day, not 540. The answer also leaves out the cost of the flake filter it
proposes: three reruns of 3 000 failures at 12.5 cents is about 1 125 dollars a day, about 2 dollars per accepted
fix even at 540.
Fix: State it plainly ("30 % of attempts end in an accepted fix, 86 % of proposals"), or keep 30 % of proposals and
reach the opposite verdict. Either way, show the break-even acceptance (the total equals 33 dollars at about 17 % of
attempts on the answer's other numbers) and count the reruns.

## iq:iv2:design-llm-systems:11  [severity: misleading]
Where: answer paragraph 5 (Round 2)
Claim: "A rollout whose sandbox times out gets no reward, not a zero, so that infrastructure failures do not teach the policy anything."
Problem: A sandbox time-out is often the policy's fault (an infinite loop, a quadratic solution, a program waiting
for input), not the infrastructure's. If every time-out is dropped, a policy can escape a negative reward on hard
tasks by writing code that never ends. That is a reward hack, and it also biases the buffer toward short rollouts,
the skew round 3 warns about. The rule as written teaches a strong candidate the wrong thing.
Fix: "Separate infrastructure failures (the sandbox crashed, the container failed to start, the time-out of a
harness health check) from the program exceeding its time limit. Drop the first, with a counter. Score the second
as a failure, since a program that does not finish is a wrong answer."

## iq:iv2:design-llm-systems:8  [severity: misleading]
Where: answer paragraph 3 (Round 2)
Claim: "while the share of hard requests kept on the small model rises from 0.2 to 0.9, 2.7 and 6.4\,\%"
Problem: `router_sweep` returns `(is_hard & ~large).mean()`, which is the share of all requests that are hard and
kept small. It is not the share of hard requests. With 40 % hard and scores N(2, 1), threshold 1 keeps Φ(−1) =
15.9 % of hard requests on the small model, which is 6.3 % of all requests. A reader comparing this sweep with round
1's "90 % of hard requests" (10 % kept small) will misjudge the trade-off by 2.5 times.
Fix: "while the share of all requests that are hard but answered by the small model rises from 0.2 to 0.9, 2.7 and
6.4 %, that is 0.5, 2.3, 6.7 and 16 % of the hard requests."

## Chapter 16 against chapters 17–20  [severity: misleading]
Where: ch. 16, "How the worked prompts read" (the paragraph after the opening example) and "The steps"
Claim: "In a worked answer, the rounds go on to the model, the evaluation, the bottleneck and the failures, each with an interruption and a stop mark" and "What you would build first, two minutes ... could this person start on Monday?"
Problem: Every one of the 44 worked answers has exactly three rounds (36/36/36/24 `\ivround` in ch. 17–20, no
`\ivround{4}`). None ends with the "build first" step: a grep for build first, first version, order of work and
smallest version finds a single loose hit in all four chapters. Several answers have no evaluation round (see the
depth section). So ch. 16 promises a structure the chapters do not deliver, and a reader who models their own answer
on the worked ones will skip two of the seven steps ch. 16 tells them never to drop. Also: the stated times add up to
37–42 minutes (5+5+10+5+5–10+5+2), not "about 45".
Fix: Either deepen the answers to the promised arc (see the depth section), or reword ch. 16 to describe three rounds
and say which steps each worked answer leaves to the reader. Change "about 45" to "about 40, plus the introductions".

## Chapters 17–20: the accelerator is never stated  [severity: ambiguous]
Where: the chapter openings of ch. 17–20 (none has one), and the many answers that use it
Claim: e.g. llm-systems:2 "a step reads them in 11.3\,ms"; llm-systems:4 "about 430 accelerator-hours"; llm-systems:12 "about 44\,000 tokens per second"; applied-systems:3 "5 minutes at 40\,\% of peak"; multimodal:4, :5, :7, :8 "at 40\,\% of peak"
Problem: The scripts all assume 1 PFLOP/s bf16, 3 TB/s, 80 GB and 2 dollars an hour (ch. 15's opening paragraph),
but ch. 17–20 never say so. Only llm-systems:1, applied-systems:1 and classic-ml:1 state the 10¹⁵ peak, and only
multimodal:1 states the price. A reader who opens ch. 17 at prompt 2 or 4 cannot reproduce 11.3 ms or 430
accelerator-hours, and ch. 16 itself says "Say the hardware's speed and price as assumptions, never as facts". The
brief notes that ch. 14 and 15 fix their accelerator at the top; the design chapters need the same.
Fix: Add to the opening of each of ch. 17–20 (or once in ch. 16, "Estimating aloud", referenced from each): "Unless a
prompt says otherwise, an accelerator has 80 GB, 1 000 TFLOP/s in bf16, 3 TB/s, rents at 2 dollars an hour, and
reaches 40 % of peak in training and in prefill at half of peak where stated."

## iq:iv2:design-classic-ml:10  [severity: incomplete]
Where: answer paragraph 2 (Round 1), and the whole answer
Claim: "the top band ... is removed automatically; the middle goes to people; the rest is left up and sampled."
Problem: The prompt asks for "the chain of classifiers and people", but the people are never sized. The middle band
could hold anything from tens of thousands to about a million posts a day (1.05 million posts leave stage two), and
that number is the design's main cost and its bottleneck. Ch. 16 calls an unsized bottleneck a weak answer.
Fix: Assume a share of stage-two output in the middle band (say 30 % of 1.05 million, about 310 000 a day), give the
review time (30 s), and size it: about 2 600 review hours a day, about 330 reviewers on eight-hour shifts. Then say
how the thresholds trade automation precision against that headcount.

## iq:iv2:design-multimodal:6  [severity: incomplete]
Where: summary and answer paragraph 1; also the interviewer's line in round 2
Claim: "send pages that fail to a person"
Problem: Three million pages a month, with only 85 % of 8-line invoices fully right, puts a large share of pages in
the human queue. The answer never says how large, how many people that takes, or how fast entries must post, which
is the cost a senior interviewer would ask about first (applied-systems:8 does exactly this sizing). Separately, the
misreading "1\,240\,50" prints as "1 240 50". That shows no clear locale error. "1.240,50", read as 1.24, or a lost
decimal point (124 050) would make the point.
Fix: Add the queue. For example, if 15 % of pages fail a check and a person fixes one in 60 s, that is 450 000 pages
and 7 500 hours a month, about 47 people at 160 hours, before any month-end peak. Write the misread total as
"1.240,50 read as 1.24".

## iq:iv2:design-classic-ml:3  [severity: incomplete]
Where: whole answer
Claim: (no evaluation anywhere in the answer)
Problem: The answer has no offline or online evaluation: no metric, no test, no experiment design. Ch. 16 calls this
"the most common weak answer, and the easiest to avoid". It also never treats the issue specific to news: twenty
outlets publish the same story, so near-duplicate stories must be clustered or the feed fills with one event.
Fix: Add a round on evaluation (an online experiment on sessions read and return visits, with clickbait guarded by
dwell time or a survey, and an offline replay on held-out days) and a sentence on clustering same-story articles.

## iq:iv2:design-llm-systems:9  [severity: incomplete]
Where: answer paragraphs 2 and 5 (Rounds 1 and 3)
Claim: "a question reloads it at 25\,GB/s per accelerator, 1.3\,s, then decodes" and "Keep caches on local disk next to the group"
Problem: (1) The answer never sizes the fleet. A group of 8 holds 1.8 M tokens of cache, so it can serve one
million-token document at a time, and every decode step reads 262 GB of cache: 262/8/3 TB/s = 10.9 ms plus 5.8 ms
of weights, about 17 ms a token at batch one. The answer gives neither how many groups the customers need nor that
concurrency is one document per group, and that is the bottleneck of this design. (2) The 1.3 s reload assumes
25 GB/s per accelerator, 200 GB/s per group, which host memory can give but local disks usually cannot (a few NVMe
drives give about 7 GB/s each). Yet round 3 moves the caches to local disk. (3) Legal documents are confidential,
and a cached document must be reachable only by its owner (the cache key includes the customer). A senior
interviewer would raise all three.
Fix: Add the decode cost per token and the one-document-per-group limit, with a fleet size from an assumed number of
active documents. Give the reload time from disk at a stated disk bandwidth (about 4–5 s at 60 GB/s per group). Add
the per-customer cache isolation.

## iq:iv2:design-applied-systems:6  [severity: incomplete]
Where: whole answer
Claim: "auto-approve small refunds that pass the rules"
Problem: 85 % of 20 000 refunds, 17 000 a day, are paid with no person involved, and the answer never says how their
errors are measured. A random audit of auto-approved refunds is the obvious check, since round 3 plants cases only in
the human queue. It also leaves out idempotency on the payment call, the double-refund risk that
applied-systems:7 treats as the core of its round 2.
Fix: Add a random audit of auto-approved refunds (for example 1 %, 170 a day) with its error rate reported, and say
that the payment service accepts each approved proposal ID once.

## iq:iv2:design-multimodal:3  [severity: incomplete]
Where: summary and answer paragraph 2 (Round 1)
Claim: "hand over to staff on request, on repeated misunderstanding, and for anything clinical"
Problem: A clinic's booking line will get callers describing an emergency, and for those a handover to staff in a
queue is the wrong response. The agent must give emergency instructions at once. A senior interviewer would certainly
raise this safety requirement for a health line. The answer also leaves the turn latency as "the same as any voice
product" with no number, and does not size the staff who take handovers.
Fix: Add "urgent symptoms trigger an immediate scripted emergency instruction and a transfer, never a queue". Give a
turn-latency target (for example under 1 s from end of speech to first audio). Size the handover staff from an
assumed handover share.

## iq:iv2:design-applied-systems:8  [severity: incomplete]
Where: answer paragraph 3 (Round 2)
Claim: "about 3\,300 hours a month, 21 people at 160 hours"
Problem: The four-hour promise applies to files that need review too, and the answer itself sizes the models for a
month-end peak three times the average. Reviewers sized for the monthly average (21) cannot clear a peak hour's
fields within four hours. About 60 reviewers would be needed during the peak, or the promise breaks for reviewed
files.
Fix: Add "at the month-end peak, review needs three times the average rate, about 60 people for those days, or a
promise that excludes fields sent to review".

## iq:iv2:design-classic-ml:12  [severity: minor]
Where: summary and answer paragraph 3 (Round 2)
Claim: "measures a 10\,\% error rate within 0.7 points"
Problem: 0.67 points is one standard error (√(0.1·0.9/2 000)). A 95 % interval is ±1.3 points, so "within 0.7
points" overstates the precision. The audit is also "reported per policy and language", and per slice it has far
fewer items. Finally, the audit samples removals, so it measures only wrong removals. The prompt asks "how often the
removal system is wrong", which also covers missed violations.
Fix: "with a standard error of 0.7 points (±1.3 at 95 %), larger per policy and language". Add one sentence on
sampling posts left up to estimate missed violations (as classic-ml:10 round 3 does).

## iq:iv2:design-classic-ml:1  [severity: minor]
Where: answer paragraph 5 (Round 3)
Claim: "20 billion impressions a day give a million new videos about 1\,000 impressions each, which measures a 2\,\% click rate within 0.44 points"
Problem: 20 billion requires 10 videos shown per request, an assumption round 1 never states (it gives 40 requests and
500 candidates). A short-video feed is also rarely measured by clicks. And 0.44 points is one standard error, not a
bound.
Fix: State "10 videos shown per request" in round 1. Use "a 2 % like rate (or completion rate), with a standard error
of 0.44 points".

## iq:iv2:design-classic-ml:11  [severity: minor]
Where: summary and answer paragraph 1 (Round 1)
Claim: "about 280 people when graphic content limits each to six hours of review"
Problem: 278 is reviewer-days per day. Review runs every day of the week, so with five-day weeks the headcount is
about 278 × 7/5 = 390, before leave, training and breaks. "People" here will be read as headcount.
Fix: "278 reviewers on duty each day, about 390 people on five-day weeks before leave and training".

## iq:iv2:design-classic-ml:5  [severity: minor]
Where: answer paragraph 5 (Round 3)
Claim: "Pool the top 20 of both systems for 200 real queries ... 4\,000 judgements, 200 hours"
Problem: The union of two top-20 lists has between 20 and 40 results per query, so the pool holds 4 000 to 8 000
judgements (200 to 400 hours). 4 000 assumes the two systems return the same 20 results, which is exactly what the
experiment is testing for.
Fix: "up to 8 000 judgements, 200 to 400 hours depending on overlap, about 6 000 if half the results are shared".

## iq:iv2:design-applied-systems:3  [severity: minor]
Where: answer paragraph 5 (Round 3)
Claim: "the standard error is 2.6 points, so a change must move recall by more than about 5 points to be seen"
Problem: A difference between two systems measured on separate draws has a standard error of √2 × 2.6 = 3.7 points,
so about 7 points are needed at 95 %. Measured on the same 300 questions, the paired test (which the sentence then
mentions) is more sensitive. "About 5 points" is right for neither.
Fix: "about 7 points if the two are compared unpaired; paired on the same questions, the threshold depends on how
many questions change, often 2–3 points".

## iq:iv2:design-llm-systems:3  [severity: minor]
Where: answer paragraph 4 (Round 2)
Claim: "keeping the minimum, maximum and last value per bucket so that spikes survive: 16\,MB for the plot"
Problem: 16 MB is 1 000 curves × 1 000 points × 16 bytes, one value per bucket. Three values per bucket are 48 MB
(or 16 MB only if a point shrinks to about 5 bytes per value).
Fix: "about 48 MB with minimum, maximum and last per bucket, or 16 MB at one value per bucket".

## iq:iv2:design-llm-systems:12  [severity: minor]
Where: answer paragraphs 2–3 (Round 1) and paragraph 4 (Round 2)
Claim: "decodes about 44\,000 tokens per second at a batch of 256, so 39 minutes" and "the standard error of the difference is about 0.5 points, so 2.5 is real"
Problem: (1) As in llm-systems:2, the step time ignores the cache. At batch 256 with about 1 000 tokens of context,
a 70 B model with 8 cache heads (328 kB a token) reads about 10.5 GB of cache per accelerator a step on top of
17.5 GB of weights: about 9.3 ms, 27 500 tokens/s, about an hour of generation, not 39 minutes. (2) The rule is "no
drop of more than 2 points", so a 2.5-point drop with SE 0.5 is only 1 SE beyond the margin. The gate fails because
non-inferiority cannot be shown, not because the drop is "real" (it is real against zero). (3) The non-inferiority
test is one-sided but uses the two-sided z values 1.96 and 3.29.
Fix: Include the cache in the step time ("about an hour"). Say "the drop is 5 SE from zero but only 1 SE beyond the
2-point margin, so non-inferiority is not shown and the rule says no". Use one-sided z (1.645 and 3.09) or say that a
two-sided level is used for safety.

## iq:iv2:design-applied-systems:12  [severity: minor]
Where: summary
Claim: "Serve the model with weights in 4 bits or with an 8-bit cache, since bf16 weights leave room for only about 350 contexts of 4\,096 tokens; expect about 25 sequences decoding at once ... far below either limit"
Problem: The sentence gives the load as 25 sequences, far below the bf16 limit of 350, so the "since" does not
support the recommendation. The reason for 4-bit or an 8-bit cache appears only in round 2 (the 500 contexts the
customer cites).
Fix: "bf16 fits about 350 contexts of 4 096 tokens, far above the 25 sequences decoding on an ordinary day; switch to
an 8-bit cache only if hundreds of long contexts must stay resident."

## iq:iv2:design-multimodal:2  [severity: minor]
Where: answer paragraph 1 (Round 1)
Claim: "Say 10\,TFLOP/s usable at 30\,\%"
Problem: "Usable" suggests that 10 TFLOP/s is already the achievable rate. The arithmetic divides by 3 × 10¹²,
treating 10 as the peak and 30 % as the share reached. A reader who takes "usable" literally gets a prefill of
0.3 s and a car path of 0.8 s, which reverses the comparison with the cloud.
Fix: "Say a peak of 10 TFLOP/s, of which 30 % is reached".

## iq:iv2:design-multimodal:4  [severity: minor]
Where: answer paragraph 1 (Round 1)
Claim: "each denoising step costs 4\,TFLOPs at 1\,024 pixels"
Problem: 1 024 pixels is a 32 × 32 image. The intended size is 1 024 × 1 024 (about a megapixel).
Fix: "at 1 024 × 1 024 pixels".

No finding: iq:iv2:design-llm-systems:4, iq:iv2:design-classic-ml:8, iq:iv2:design-llm-systems:7,
iq:iv2:design-applied-systems:7, iq:iv2:design-llm-systems:10, iq:iv2:design-llm-systems:1,
iq:iv2:design-applied-systems:10, iq:iv2:design-multimodal:7, iq:iv2:design-llm-systems:6, iq:iv2:design-classic-ml:6,
iq:iv2:design-classic-ml:7, iq:iv2:design-multimodal:5, iq:iv2:design-multimodal:1, iq:iv2:design-classic-ml:2,
iq:iv2:design-applied-systems:1, iq:iv2:design-applied-systems:2, iq:iv2:design-applied-systems:9,
iq:iv2:design-classic-ml:4, iq:iv2:design-applied-systems:11, iq:iv2:design-llm-systems:5,
iq:iv2:design-applied-systems:5 (numbers re-derived and correct; where a number rests on the unstated accelerator, it
is covered by the cross-chapter finding above).

## Depth of the design answers

**Verdict: correct and numerate, but thin. They need deepening.** Every one of the 44 answers is a single page:
three rounds of about 350–430 words (16 400 words across ch. 17–20). The arithmetic is careful and every trade-off
named is real. But each answer covers only about half of the seven steps ch. 16 teaches. All 44 leave out the "what
you would build first" close, most leave out a sized bottleneck or a failure walk, and nine have no evaluation plan.
A real 45-minute senior round produces three or four times this much. In 15 of the 44, a senior interviewer would
find a major consideration missing. The deepening I would make: a fourth and fifth round for every prompt (the
bottleneck sized with a number, then failures and the first version to build), plus the specific gaps below.
Lengthening the existing rounds is not the fix.

Per answer: **thin** means a major consideration a senior interviewer would certainly raise is missing;
**adequate** means it holds up, with smaller gaps only.

Ch. 17, Designing LLM Systems:
- llm-systems:1, fine-tuning service. Thin (borderline). No batching of many adapters in one forward pass (the
  serving throughput question). Nothing on misuse: customers fine-tuning safety away, so their training data needs
  moderation.
- llm-systems:2, batch API. Adequate apart from the cache defect. Does not say that this demand is prefill-heavy.
- llm-systems:3, metrics store. Adequate for a three-star prompt.
- llm-systems:4, pretraining data pipeline. Thin:
  - no decontamination against evaluation sets;
  - no toxicity or safety filtering;
  - no data mixture or weighting by domain;
  - personal-data scrubbing appears only in the summary;
  - no licence, robots.txt or opt-out handling at crawl time.
- llm-systems:5, training control plane. Adequate, the strongest of the 44.
- llm-systems:6, shared pool. Adequate.
- llm-systems:7, multi-region fleet. Thin:
  - no data residency (EU traffic may not be allowed to fail over abroad);
  - no canary metrics or rollback trigger;
  - nothing on how weights reach three regions;
  - nothing on using the 50 % headroom for preemptible work when no region has failed.
- llm-systems:8, model router. Adequate.
- llm-systems:9, long-context serving. Thin: no fleet or concurrency sizing (one document per group), no decode cost,
  no isolation of each customer's cache.
- llm-systems:10, evaluation service. Adequate. Missing: versioning of the test sets, teams overfitting to fixed
  sets, per-slice reports.
- llm-systems:11, RL rollouts. Thin:
  - no split of accelerators between generation and training;
  - no serving of the reward model;
  - no monitoring for reward hacking;
  - the time-out rule above.
- llm-systems:12, release gate. Adequate. Missing: for dangerous-capability evaluations, a rise in capability is what
  should trigger more safeguards, but the gate treats every capability metric as "no worse is fine". Also missing:
  contamination.

Ch. 18, Designing Applied Systems:
- applied-systems:1, permissioned retrieval. Adequate.
- applied-systems:2, support assistant. Adequate. No offline correctness evaluation before launch.
- applied-systems:3, code search. Adequate. No latency target; no repository permissions.
- applied-systems:4, CI-fixing agent. Adequate apart from the acceptance defect.
- applied-systems:5, research assistant. Adequate. No ranking of source credibility; no evaluation of whole reports.
- applied-systems:6, refund agent. Thin: no audit of the 17 000 automatic approvals a day; no idempotency on payment.
- applied-systems:7, claims workflow. Thin (borderline). No volume, latency or cost. The person "on the payout" is
  never sized.
- applied-systems:8, lender extraction. Adequate. Review staffing at the peak is missing.
- applied-systems:9, utility chat with staffing. Adequate. Chat agents usually handle two or three chats at once,
  which changes the Erlang sizing, and there is no allowance for absence.
- applied-systems:10, clinical letters. Adequate.
- applied-systems:11, cost limit. Adequate.
- applied-systems:12, on-premises deployment. Thin:
  - a single 8-accelerator machine is a single point of failure, and nothing says what happens when it fails;
  - no authentication or single sign-on;
  - no admission control at peak;
  - nothing on the open model's licence.

Ch. 19, Designing Classic ML Systems:
- classic-ml:1, video feed. Adequate. At 11.6 M scores a second the bottleneck is feature fetching, not ranker
  compute, and it is not discussed.
- classic-ml:2, marketplace. Adequate.
- classic-ml:3, news. Thin: no evaluation, no clustering of same-story articles, no diversity, no scale numbers.
- classic-ml:4, product search. Adequate.
- classic-ml:5, legal search with a language model. Adequate. The latency the language model adds to search is not
  addressed.
- classic-ml:6, query understanding. Adequate.
- classic-ml:7, click model. Adequate.
- classic-ml:8, auction inputs. Adequate; this is a conceptual prompt.
- classic-ml:9, budget pacing. Adequate apart from the profile defect.
- classic-ml:10, moderation cascade. Thin:
  - the human stage is never sized;
  - no adversarial adaptation;
  - nothing on images or video.
- classic-ml:11, review queues. Adequate.
- classic-ml:12, appeals. Adequate. Missed violations are not measured.

Ch. 20, Designing Multimodal Products:
- multimodal:1, transcription. Adequate.
- multimodal:2, car assistant. Thin:
  - no evaluation;
  - no privacy or data handling;
  - no wake word, cabin noise or several speakers;
  - no driver-distraction constraints.
- multimodal:3, clinic phone agent. Thin: no emergency path, no latency number, staff not sized.
- multimodal:4, text-to-image. Thin:
  - no hard block, hash matching or legal reporting for sexual content involving minors, which any senior safety
    interviewer raises first for this product;
  - no latency or queue numbers at peak.
- multimodal:5, visual search. Adequate. No query rate or latency.
- multimodal:6, invoices. Thin: the human queue, throughput and posting deadline are never sized.
- multimodal:7, video archive search. Adequate. Missing: serving the approximate nearest-neighbour index at 1.1 TB;
  rights metadata.
- multimodal:8, clip generation. Thin: its central cost number is unsound (above); no queue wait numbers.
