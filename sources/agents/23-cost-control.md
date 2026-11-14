# 23. Cost Control --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Half the questions a support assistant gets are easy, and the expensive model answers all of them. A cascade sends each to the small model first; a semantic cache answers repeats for free, and answers one question with the answer to another. Each saving is measured with what it costs in errors.
- **Sections.** Where the money goes; Cascades; Caching answers; Budgets; What a saving costs.
- **Defines.** model cascade; deferral rule; response cache; semantic cache; spend limit.
- **Uses (defined elsewhere).** cost per token, blended token price, batch tier (B10 ch. 24); prompt caching, cache hit rate (B10 ch. 12); model pool (B10 ch. 14); selective prediction (B2 ch. 27); model client, rate limit (ch. 1); step budget (ch. 13); text embedding (B5 ch. 5).
- **Listing arc.** s01_bill: a generated traffic mix priced per request with ch. 1's accounting (new file); s02_two_models: ASSISTANT-S and ASSISTANT on the same items: accuracy and tokens; s03_cascade: answer with the small model when its first-token margin clears a threshold, else defer; s04_threshold: accuracy against cost as the threshold moves; s05_exact_cache: exact-match cache: hit rate on repeated questions; s06_semantic: embedding-similarity cache: more hits, and wrong answers to near questions; s07_threshold_cache: the similarity threshold against wrong-answer rate; s08_runaway: an agent in a loop with no spend limit (bounded by the step's cap); s09_limits: per-task and per-day spend limits; what happens at the limit; s10_total: the bill and the error rate for each combination
- **Staged failures.** wrong: a semantic cache answers ``cancel order 17'' with the answer to ``cancel order 71''; wrong: a cascade threshold tuned on easy traffic sends hard traffic to the small model; hangs: an agent loop that spends without limit; bounded
- **Figures.** chart: accuracy against cost, cascade thresholds and the two single models; chart: hit rate and wrong-answer rate against semantic-cache threshold
- **Data.** ASSISTANT and ASSISTANT-S (cached); traffic generated and seeded in the script, said so in print; no download
- **Weekend problem.** Halving the bill: traffic shares, model costs and deferral accuracy to the named result, the cheapest cascade and cache settings that keep the error rate within a stated margin, checked on s10.
- **Facts to verify.** dated: public per-token prices of two or three providers' models (pricing pages), with dates; Book 10 ch. 24's box cited if current; Chen et al. 2023, FrugalGPT, arXiv 2305.05176, cited for cascades; dated: provider batch and cache discounts (documentation)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Anthropic pricing page: dollars a million tokens, input and output, Claude Opus 5.5 4 and 20, Claude Sonnet 5.5 2 and 10, Claude Haiku 5.5 0.10 and 0.50, for prompts up to 100,000 tokens; Batch API gives "a 50 percent discount on both input and output tokens"; a 5-minute cache write costs 1.25 times the base input price, a cache hit 0.1 times on most models | Anthropic documentation | https://platform.claude.com/docs/en/about-claude/pricing | 2026-11-14 | read | dat:ag:cost-control:prices; dat:ag:cost-control:discounts; omsources |
| F2 | OpenAI pricing page, Standard tier, dollars a million tokens, input, cached input, output: gpt-6-astra 10, 1, 50; gpt-6.1-sol 2, 0.10, 10; gpt-6-luna 0.10, 0.01, 0.50; Batch listed as its own lower prices among the tiers Standard, Batch, Flex, Fast and Ultrafast; "Priority processing was renamed Fast mode on July 30, 2026." | OpenAI documentation | https://developers.openai.com/api/docs/pricing | 2026-11-14 | read | dat:ag:cost-control:prices; dat:ag:cost-control:discounts; omsources |
| F3 | Chen, Zaharia, Zou, "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance", arXiv 2305.05176, submitted 9 May 2023: an LLM cascade that learns which combinations of LLMs to use for different queries; can match the performance of the best individual LLM (GPT-4) "with up to 98% cost reduction" or improve accuracy over GPT-4 by 4% at the same cost | arXiv | https://arxiv.org/abs/2305.05176 | 2026-11-14 | abstract read | Cascades section; omsources |
