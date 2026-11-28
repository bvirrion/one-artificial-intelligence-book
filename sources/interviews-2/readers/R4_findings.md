# R4 findings (chapters 10 interpretability-and-alignment, 11 safeguards-and-security, 12 hardware-and-kernels)
Read: 85 of 85 questions, in the shuffled order.

Checks: every closed-form number re-derived by hand or with scripts in my scratch directory; the three chapters'
`tests/test_solutions.py` pass (84 passed); the DP-SGD epsilons of safeguards:12 were recomputed with an independent
integer-order RDP implementation (7.47, 11.89, 11.05, 3.94, 5.03: they match `lab.dp`).

## iq:iv2:interpretability-and-alignment:22  [severity: wrong]
Where: answer paragraph 1 (last sentence) and paragraph 3
Claim: "Auditing a fixed early window is easy to wait out, so audits must be spread across the deployment, unpredictably." / "Safety near the audited share, 2 %, scaled up a little, is the general result for a single fixed window. Random audits throughout help only as much as their share, unless a caught attack ends the deployment, in which case the attacker must evade every audit before its winning attack."
Problem: In this game the attacker needs one unaudited attack and a caught attack already ends the deployment. With 2 % of tasks audited at random through the deployment, the attacker attacks once and is caught with probability 0.02: safety 2 %, which is *worse* than the 9.5 % of the upfront window computed just above. So the answer's own model contradicts its recommendation, and paragraph 3 says so in its next sentence ("help only as much as their share"). The "unless a caught attack ends the deployment ... evade every audit before its winning attack" clause does not apply: a caught attack ends this deployment too, and with one winning attack needed there are no earlier audits to evade. Also "scaled up a little" undersells the factor: the optimum gives safety = 1 − (1−a)·a^{a/(1−a)} ≈ a(1 + ln(1/a)) = 0.0952 for a = 0.02, almost five times the audited share (checked numerically: 0.09520).
Fix: Lesson: an untargeted audit of a share a of tasks buys safety of order a(1 + ln 1/a) at best when upfront (9.5 % here) and exactly a when spread at random (2 %); timing cannot rescue an audit that does not look at suspicion. What helps is targeting the audits with a monitor (questions 16 and 23), or a game in which the attacker needs several successful attacks (then random spreading does help, since each attack must pass). Replace "scaled up a little" by "about a(1 + ln(1/a)), here 4.8 times the audited share".

## iq:iv2:hardware-and-kernels:3  [severity: wrong]
Where: answer paragraph 1
Claim: "The softmax takes about five times as long as the product that made its input. ... The QK^T product is ... 1.37 × 10^11 FLOPs, 0.14 ms at peak."
Problem: The product's time is quoted at peak compute, but the product writes the 1.07 GB of scores itself, and question 6 of the same chapter shows that $QK^\top$ with its scores written has an intensity of about 120, below the ridge of 312, i.e. memory-bound. Its roofline time is max(0.137 ms, (32 × (2 × 4096 × 128 × 2 + 4096² × 2)) B / 3.2 TB/s) = max(0.137, 1.141 GB / 3.2 TB/s) = 0.357 ms. The softmax (0.671 ms) is then about 1.9 times the product, not five. The two answers contradict each other.
Fix: "The $QK^\top$ product does 1.37 × 10^11 FLOPs (0.14 ms at peak) but must write 1.07 GB of scores, so at best it takes 0.36 ms, memory-bound; the softmax then reads and writes 2.15 GB, 0.67 ms, about twice as long. Together the score traffic costs about 1.0 ms, seven times the product's arithmetic." The fusion argument becomes stronger, not weaker.

## iq:iv2:hardware-and-kernels:28  [severity: wrong]
Where: answer paragraph 1
Claim: "Powers of two give 13 shapes and waste about 33 % of the tokens on padding; multiples of 256 give 16 shapes and waste about 6 %."
Problem: The question asks "what share of the tokens are padding". `iv_hardware.buckets` returns `padded.sum() / lens.sum() - 1`, the padding relative to the *real* tokens (0.333 and 0.062). As a share of the tokens processed, padding is 0.333/1.333 = 25.0 % for powers of two and 0.0622/1.0622 = 5.9 % for multiples of 256. "128 tokens against an average length of 2 048" is also the relative-to-real form. (The later "save a fifth of the computation", 1 − 1.062/1.333 = 20 %, is right.)
Fix: "Powers of two make 25 % of the processed tokens padding (a third more tokens than the real ones); multiples of 256 make 5.9 % padding (6 % more)."

## iq:iv2:safeguards-and-security:1  [severity: wrong]
Where: answer paragraph 3, last sentence
Claim: "Measure the two stages' misses together: if they miss the same requests, the second stage cannot recover them, and the recall is lower than the product suggests."
Problem: In a cascade a request is caught only if both stages flag it, so the second stage never "recovers" what the first missed. With the stem's numbers the 90 % is already conditional on what the large classifier sees, so 0.98 × 0.9 is exact. If instead the second stage's 90 % were measured on all harmful traffic, overlapping misses would make its recall on the 98 % passed to it higher (up to 0.90/0.98 = 91.8 %), so the cascade's recall would be *higher* than the product (up to 90 %), not lower. Positive correlation of misses lowers recall for layers that must each be beaten (question 2), not for an AND cascade.
Fix: "Measure the second stage's recall on what the first stage passes, not on all harmful traffic: the cascade's recall is the first stage's recall times that conditional recall, and a stand-alone recall for the second stage can be far from it either way."

## iq:iv2:interpretability-and-alignment:30  [severity: misleading]
Where: answer paragraph 1 and \textbf{Audit and defer}, \textbf{Trajectories}
Claim: "Monitor every action with the trusted monitor, summed over each task's trajectory. ... Per single-action attack, that audits 28 % and defers 36 % ... With five-action attacks and a summed score, the audit catches 97 %."
Problem: The protocol scores a task by the sum of its actions' scores, but the 28 % uses d' = 2 at the task level, which only holds if the task has one action. For a task of n actions with one attack action, the summed score's shift is 2/√n: at n = 5, P(Z > 2.576 − 0.894) = 4.6 %, not 28 %. The 97 % assumes, in turn, that the task has exactly five actions and all five carry the attack. A summed score alone therefore trades away the concentrated attacks; the design needs both a max (or top-k) statistic and a sum, each calibrated on benign task lengths (with a max over 5 actions at 0.5 % per task: 13.8 % of single-action attacks). Also the stem asks what is "resampled", and the answer never discusses resampling (drawing a fresh action from the untrusted model when one is suspicious, and using the resamples as extra evidence), which is the standard third option an interviewer expects.
Fix: Score each task by the maximum action score and by the sum, audit the top 0.5 % on a combined statistic calibrated on benign trajectories, and state the numbers per assumption: single-action attack in a one-action task 28 % audited; in a five-action task 13.8 % with a max score and 4.6 % with a sum; a five-step attack in a five-action task 97 % with the sum. Add a paragraph on resampling suspicious actions.

## iq:iv2:safeguards-and-security:12  [severity: misleading]
Where: answer paragraph 3
Claim: "A smaller sampling rate with more steps at equal epochs helps, here from 11.0 to 5.0, because each example is seen in fewer steps' worth of signal relative to noise."
Problem: 11.0 is rate 0.01 for 20 000 steps, which is 200 epochs; the equal-epoch comparison for rate 0.005 and 20 000 steps (100 epochs) is rate 0.01 for 10 000 steps, ε = 7.5 (paragraph 1 says so correctly). The explanation is also not the mechanism: amplification by subsampling makes the per-step Rényi cost roughly proportional to q², so halving q and doubling the steps roughly halves the total.
Fix: "... helps, here from 7.5 to 5.0 at the same 100 epochs, because the per-step privacy cost falls roughly as the square of the sampling rate, faster than the number of steps grows."

## iq:iv2:safeguards-and-security:16  [severity: misleading]
Where: answer paragraph 3
Claim: "Larger batches give fewer steps per epoch, so for a fixed number of epochs and ε, the noise multiplier can stay similar while the noise per step shrinks."
Problem: The multiplier does not stay similar. With the chapter's own accountant, holding ε = 7.47 at δ = 10^-5 and 100 epochs: q = 0.01 needs σ = 1.0; q = 0.02, σ = 1.27; q = 0.04, σ = 1.66; q = 0.16 (16× the batch), σ = 3.09. The noise on the averaged gradient, σ/B, still falls, but by about 5× for a 16× batch, not 16×. (Script `dp2.py` in my scratch directory, brentq over `lab.dp.rdp_epsilon`.)
Fix: "... for a fixed number of epochs and ε, the noise multiplier must rise, roughly as the square root of the batch (here from 1.0 to 3.1 for a 16-fold batch), but the noise on the averaged gradient still falls (about fivefold), which is why large batches pay."

## iq:iv2:safeguards-and-security:24  [severity: incomplete]
Where: answer, \textbf{Layers}/\textbf{Permissions}
Claim: "Treat uploaded documents as untrusted input ... A detector on retrieved documents."
Problem: The knowledge base is shared and customers upload to it, so the first question a senior interviewer raises is scoping: may one customer's upload be retrieved into another customer's conversation at all? Without per-customer (tenant) scoping of uploads, one upload poisons answers for every customer and a document can carry another customer's personal data into the wrong conversation. The answer only filters retrieved documents; it never isolates them. The stem also asks what each layer costs; only the cascade is costed.
Fix: Add: uploads are retrievable only in their uploader's own conversations (or after review before entering the shared base), with the shared base curated by staff; then the injection exposure applies to the uploader's own refunds only, which the per-order refund permission already bounds. Give a cost line for the document detector (per retrieved document) and the holdback latency.

## iq:iv2:interpretability-and-alignment:9  [severity: minor]
Where: answer paragraph 1
Claim: "Its direction has cosine 0.67 with the property and 0.69 with the confound: it learned mostly the confound."
Problem: The two cosines are almost equal, so as written they do not show "mostly the confound"; a reader is left puzzled. What makes the confound dominate is that its planted signal is four times stronger (2.0 against 0.5 in `confound_probe`), so the probe's score moves about 0.69 × 2.0 = 1.38 with the confound against 0.67 × 0.5 = 0.34 with the property.
Fix: "... cosine 0.67 with the property and 0.69 with the confound; since the confound's signal is four times stronger, the probe's score moves about four times more with the confound than with the property: it relies mostly on the confound."

## iq:iv2:hardware-and-kernels:29  [severity: minor]
Where: answer paragraph 1
Claim: "Materialised causal attention moves ... 34 GB, 10.7 ms on top of its 1.1 ms of FLOPs"
Problem: The model behind the 25.8 ms takes each kernel's roofline time as the maximum of compute and memory time (`roof_time`), not their sum: unfused attention counts 11.07 ms (35.4 GB including Q, K, V and the output, over 3.2 TB/s), not 10.7 + 1.1 = 11.8 ms. The 25.8 ms and the 43 % are right; the phrase "on top of" is not.
Fix: "... moves 35 GB with its inputs and output, 11.1 ms, which hides its 1.1 ms of FLOPs; fused, it costs its 1.1 ms."

## iq:iv2:safeguards-and-security:25  [severity: minor]
Where: answer paragraph 1 against \textbf{Settings}
Claim: "target ε ≤ 4 per user at δ below one over the number of users" / "With 100 000 users ... gives ε = 3.9 at δ = 10^-5"
Problem: With 100 000 users, δ = 10^-5 is exactly one over the number of users, not below it; the plan breaks its own rule.
Fix: Use δ = 10^-6 (or say "δ at most one over the number of users"), and give the ε the accountant returns at that δ.

No finding: iq:iv2:interpretability-and-alignment:19, iq:iv2:interpretability-and-alignment:15, iq:iv2:hardware-and-kernels:1, iq:iv2:interpretability-and-alignment:27, iq:iv2:hardware-and-kernels:23, iq:iv2:hardware-and-kernels:6, iq:iv2:safeguards-and-security:5, iq:iv2:hardware-and-kernels:30, iq:iv2:safeguards-and-security:13, iq:iv2:safeguards-and-security:6, iq:iv2:interpretability-and-alignment:28, iq:iv2:interpretability-and-alignment:12, iq:iv2:safeguards-and-security:3, iq:iv2:hardware-and-kernels:2, iq:iv2:interpretability-and-alignment:5, iq:iv2:safeguards-and-security:14, iq:iv2:hardware-and-kernels:5, iq:iv2:safeguards-and-security:21, iq:iv2:interpretability-and-alignment:13, iq:iv2:hardware-and-kernels:13, iq:iv2:hardware-and-kernels:27, iq:iv2:safeguards-and-security:17, iq:iv2:interpretability-and-alignment:2, iq:iv2:hardware-and-kernels:19, iq:iv2:hardware-and-kernels:4, iq:iv2:hardware-and-kernels:21, iq:iv2:hardware-and-kernels:26, iq:iv2:safeguards-and-security:9, iq:iv2:hardware-and-kernels:7, iq:iv2:interpretability-and-alignment:21, iq:iv2:interpretability-and-alignment:6, iq:iv2:interpretability-and-alignment:14, iq:iv2:hardware-and-kernels:25, iq:iv2:safeguards-and-security:22, iq:iv2:safeguards-and-security:7, iq:iv2:safeguards-and-security:2, iq:iv2:safeguards-and-security:8, iq:iv2:interpretability-and-alignment:4, iq:iv2:hardware-and-kernels:8, iq:iv2:interpretability-and-alignment:23, iq:iv2:interpretability-and-alignment:1, iq:iv2:interpretability-and-alignment:17, iq:iv2:interpretability-and-alignment:10, iq:iv2:safeguards-and-security:11, iq:iv2:interpretability-and-alignment:18, iq:iv2:safeguards-and-security:15, iq:iv2:interpretability-and-alignment:26, iq:iv2:safeguards-and-security:19, iq:iv2:hardware-and-kernels:9, iq:iv2:interpretability-and-alignment:20, iq:iv2:hardware-and-kernels:12, iq:iv2:safeguards-and-security:20, iq:iv2:interpretability-and-alignment:11, iq:iv2:hardware-and-kernels:15, iq:iv2:interpretability-and-alignment:3, iq:iv2:interpretability-and-alignment:8, iq:iv2:hardware-and-kernels:16, iq:iv2:interpretability-and-alignment:25, iq:iv2:safeguards-and-security:10, iq:iv2:hardware-and-kernels:10, iq:iv2:hardware-and-kernels:11, iq:iv2:safeguards-and-security:18, iq:iv2:hardware-and-kernels:22, iq:iv2:safeguards-and-security:23, iq:iv2:hardware-and-kernels:18, iq:iv2:interpretability-and-alignment:16, iq:iv2:interpretability-and-alignment:7, iq:iv2:hardware-and-kernels:14, iq:iv2:hardware-and-kernels:17, iq:iv2:interpretability-and-alignment:24, iq:iv2:hardware-and-kernels:24, iq:iv2:safeguards-and-security:4, iq:iv2:interpretability-and-alignment:29, iq:iv2:hardware-and-kernels:20
