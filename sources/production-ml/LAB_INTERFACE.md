# Book 15's lab interface

Written by Book 15's writer for `code/lab/INTERFACES.md`. A module listed under a FROZEN heading stays byte-identical
from then on; additions go in a new module, and a defect goes to the main session.

## FROZEN 2026-11-14 22:50: lab/shopworld.py

sha256 prefix `106cad07dfa1`. Tests: `code/lab/tests/test_shopworld.py` (10 tests, about 2 s). Imports numpy and pandas only.

```python
OFFSET_HOURS = -5                       # the shop's local time, UTC-5, no daylight saving; day 0 = 2025-01-01, a Wednesday
DEVICES, CATEGORIES, REGIONS            # ("app", "mobile", "desktop"), five categories, ("A", "B")
FEATURES                                # the 11 checkout columns a model may use
DEFAULT_KNOBS = {"drift": 0.5, "holiday": 1.0}
World(orders, seed, days, knobs, offset_hours)   # .labels_known_at(day) -> 0/1 Series; .describe() -> str
make_world(seed=0, days=365, users=30_000, volume=600.0, knobs=None) -> World
    # knobs: drift=s, holiday=h, covariate=(start, s), harmless=(start, s), label=(start, k), concept=(start, s),
    #        ring=(start, days, s), card_testing=(start, days)
    # orders columns: order_id ts day hour_local user_id card_id device_id device region postcode account_age_days
    #   card_age_days new_device ship_bill_mismatch coupon category n_items amount is_fraud kind chargeback label_day
    #   kind: 0 good, 1 fraud on a new account, 2 ring, 3 card testing, 4 fraud on a taken-over account
features(orders, cols=FEATURES) -> DataFrame     # device, category, region as pandas categoricals
inject(orders, fault, start_day, column="card_age_days", seed=0) -> DataFrame
    # FAULTS = cents, dropped_join, null_feature, renamed_category, duplicates
events(world, seed=1) -> DataFrame               # ts, kind (login, declined, order), user_id, card_id, device_id, order_id
demand_panel(seed=0, stores=20, items=75, days=730) -> DataFrame   # day store item units promo holiday launch_day
promotion_panel(seed=0, markets=40, weeks=52, start_week=30, effect=0.08, selection=1.0, accelerate=0.0)
    # market week orders treated post size past_growth; attrs["true_effect"]
nudge_trial(seed=0, n=20_000, push=1.2, effect=4.0) -> DataFrame   # Z D Y; attrs["true_effect"]
weekday(day)                                     # 0 = Monday
```

## FROZEN 2026-11-14 (chapter 2 capture): lab/featurestore.py

sha256 prefix `d8d2e47643a7`. Tests: `code/lab/tests/test_featurestore.py` (5 tests, under 1 s). Imports numpy and pandas only.

```python
FeatureView(name, entity, window_s, kind="order", agg="count", column=None, version=1, owner="risk", description="")
    # frozen dataclass; kind is an event kind or "any"; agg "count" or "sum" (of `column`)
FeatureStore(root, refresh_s=0, ttl_s=None)
    .register(view)            # ValueError if a changed definition keeps the same or a lower version
    .catalogue() -> DataFrame  # name version entity kind agg window_h owner description
    .ingest(events)            # keeps the log sorted by ts; .watermark = its latest ts
    .get_historical(frame, names, ts_col="ts", include_current=False) -> DataFrame
        # per row: events in [ts - window, ts), or [ts - window, ts] when include_current
    .get_online(entity, name, now) -> float
        # events in [now - window, visible), visible = floor(now / refresh_s) * refresh_s (now if refresh_s = 0);
        # NaN when ttl_s is set and now - min(visible, watermark) > ttl_s
    .materialise(name) -> Path # root/<name>_v<version>.csv: entity, ts, value just after each event (inclusive)
```

## FROZEN 2026-11-15 (chapter 6 capture): lab/shopservice.py

sha256 prefix `54a666f1939f`. Tests: `code/lab/tests/test_shopservice.py` (5 tests, about 2 s). Imports lightgbm,
numpy, pandas, the standard library's http.server and urllib, and lab.shopworld. Not for production: the standard
library's server is there so that every part of the path can be read.

```python
CHECKOUT                                   # the 10 checkout columns a request carries
CATEGORICAL = {"device": DEVICES, "category": CATEGORIES, "region": REGIONS}
FAULTS = ("utc_hour", "leaky_window")
Registry(root)
    .register(name, model, manifest) -> int    # idempotent on manifest["weights"]; LGBMClassifier or Booster
    .versions(name) -> {n: manifest}; .load(name, n) -> (Booster, manifest)
    .set_alias(name, alias, n, reason=""); .resolve(name, alias) -> int   # aliases.json, append-only history
    .promote(name, n, store, alias="production", reason="")  # ValueError if a feature version differs
hour_local(ts)                             # (ts // 3600 + OFFSET_HOURS) % 24, scalar or array
batch_features(orders, store, views) -> DataFrame   # CHECKOUT + hour_local + store.get_historical(views)
ScoringService(registry, name, store, alias="production", log_path=None, schema=None, fault=None)
    .features(order) -> 1-row DataFrame in manifest["columns"] order (online views at now = ts)
    .check(order) -> list of breaches; .score(order) -> {order_id, score, block, version}, appends to the JSONL log
    .handler()                             # GET /health, POST /score (200, 422 on a schema breach, 404)
serve(service, port) -> ThreadingHTTPServer on 127.0.0.1, in a daemon thread
post(url, payload, timeout=2.0) -> (status, body); get(url, timeout=2.0) -> body; payload(order_row) -> dict
```

## FROZEN 2026-11-15 (chapter 7 capture): lab/driftdetect.py

sha256 prefix `9dc3799d090c` (re-frozen before the chapter closed: the PSI's bins now put a value equal to an edge below it, so a 0/1 column whose deciles are all 0 gets two bins; the first freeze, `fd96c832ae02`, gave such a column a PSI of 0). Tests: `code/lab/tests/test_driftdetect.py` (3 tests, about 2 s). Imports lightgbm, numpy,
pandas, scipy.stats and scikit-learn's AUC.

```python
feature_tests(ref, cur, cols=None) -> DataFrame   # index feature; test ("ks" | "chi2"), statistic, p
    # numbers: KS statistic; categories: the largest gap in a category's share, chi-square p of the counts
psi(ref_series, cur_series, bins=10) -> float     # reference deciles (ties merged; bins (-inf, e1], (e1, e2], ...) or one bin per category; EPS 1e-4
classifier_test(ref, cur, n_perm=1_000, seed=0, n_estimators=100) -> {"auc", "p", "importance"}
    # LightGBM (15 leaves) fit on a random half, held-out AUC; p = (1 + #null >= auc) / (1 + n_perm)
confusion(pred, label) -> 2x2 array                # C[i, j] = share predicted i with label j
bbse(C, pred_cur) -> {"w", "prior_ref", "prior_cur", "q"}   # w = C^-1 q; prior_cur = w * C.sum(axis=0)
reweight(p, rate_ref, rate_cur)                    # p moved to a new base rate under label shift
```

## FROZEN 2026-11-15 (chapter 14 capture): lab/recsim.py

sha256 prefix `c0700699c430`. Tests: `code/lab/tests/test_recsim.py` (5 tests, under 1 s). Imports numpy and pandas only.
Every number is generated; the simulator alone knows tastes and true utility.

```python
CATEGORIES                     # ten category names
BUY_A, BUY_B = -3.0, 1.5       # purchase after a look: sigmoid(BUY_A + BUY_B * affinity); also the true utility
CLICK_A, CLICK_B = -1.0, 1.2   # click on an examined slot: sigmoid(CLICK_A + CLICK_B * affinity)
TASTE_WEIGHT = 2.5; ETA = 1.0; SECONDS = 86_400
examination(k, eta=ETA)        # 1 / (k + 1) ** eta, k 0-based
make_recsim(seed=0, users=5_000, items=2_000, days=120, dim=8, alpha=0.8, drift=0.5, views=20.0) -> RecWorld
RecWorld(seed, days, taste0, taste1, drift, activity, item_vec, item_bias, category, price, launch, return_rate,
         series_next, complement)
    .n_users, .n_items
    .taste(users, day)                    # sqrt(1 - w^2) taste0 + w taste1, w = drift * day / days
    .affinity(users, items, day=None)     # items (k,) -> (n, k) matrix, or (n, k) -> paired; day None = last day
    .utility(users, items, day=None)      # chance of a purchase once the user looks
    .items() -> DataFrame                 # item, category (categorical), price, launch_day: what a recommender may know
    .log(seed=1, days=None) -> DataFrame  # user item day ts purchased; views by softmax(bias + TASTE_WEIGHT * affinity)
    .show(users, slates, day=None, seed=2, eta=ETA) -> {"examined", "click", "purchase", "returned"}  # (n, k) bools
    .sessions(n, length=12, seed=3, p_series=0.5, p_complement=0.35, p_repeat=0.1) -> DataFrame
        # session user day step item; next item: series_next, else complement, else repeat, else organic
```

## FROZEN 2026-11-15 (chapter 14 capture): lab/rankmetrics.py

sha256 prefix `a06b40a2c73f`. Tests: `code/lab/tests/test_rankmetrics.py` (4 tests, under 1 s). Imports numpy only.
Rankings are 2-D integer arrays, best first; `truth` is one item per row (1-D integer array) or a list of collections.
Each function returns one value per row.

```python
hits(ranked, truth, k=None) -> (n, k) bool
recall_at_k(ranked, truth, k); precision_at_k(ranked, truth, k); reciprocal_rank(ranked, truth, k=None)
dcg_at_k(gains, k)                       # gains in rank order / log2(rank + 1)
ndcg_at_k(gains, k, ideal=None)          # DCG over the DCG of `ideal` (default `gains`) sorted; 0 where that is 0
coverage(ranked, n_items, k) -> float
bootstrap(values, n=1_000, seed=0, level=0.95) -> (mean, low, high)
```

## FROZEN 2026-11-15 (chapter 22 capture): lab/expsim.py

sha256 prefix `42c7d5ed129e`. Tests: `code/lab/tests/test_expsim.py` (9 tests, about 1 s). Imports numpy and scipy only.
A generated shop's experiment traffic, every number SIMULATED.

```python
DAYS = 14; PRE_DAYS = 28
Traffic(user, arrival, rate, buy, basket, pre_spend, pre_sessions, bot, days)   # .n
Effect(conversion=0.0, revenue=0.0, latency_ms=0.0, refund=0.0)  # relative, relative, added ms, added refund chance
Sessions(user, day, order, revenue, latency_ms, refund)
Result(estimate, se, low, high, p, control, treatment)
make_traffic(seed=0, users=100_000, days=DAYS, bots=0.05) -> Traffic
run(traffic, arm=None, effect=None, seed=0) -> Sessions   # common random numbers: arm changes outcomes only via effect
per_user(sessions, n, days=None) -> dict   # sessions orders revenue refunds latency converted; with days, (n, days) cumulated
bot_filter(traffic, arm, broken_arm=None, seed=0) -> bool array   # kept users; a broken arm's filter catches no bot
bucket(ids, salt) -> floats in [0, 1)      # splitmix64 of id XOR a sha256 key of the salt
assign(ids, salt, shares=(0.5, 0.5)) -> 0/1 array
srm(arm, shares=(0.5, 0.5)) -> (chi2, p)
difference(y, arm, relative=False, level=0.95) -> Result   # relative: delta method
cuped(y, x, arm=None) -> array
msprt(y, arm, tau, sigma2=None) -> float   # always-valid p of the normal-mixture SPRT
always_valid_p(diff, n, v, tau) -> array   # from summaries; v = variance of one treatment-minus-control pair
```

## `lab/forecasting.py` (ch. 24, FROZEN 2026-11-15, sha256 `d38b1919c990`)

Classical forecasting on numpy arrays whose last axis is time, one series (t,) or a stack (..., t).
A forecaster is f(history, h) -> (..., h). Every number it produces in the book is SIMULATED.

```python
naive(y, h); seasonal_naive(y, h, m=7); mean_forecast(y, h); moving_average(y, h, k=28)
ses_levels(y, alpha) -> (..., t); ses(y, h, alpha); SES_GRID; fit_ses(y, grid=SES_GRID) -> alpha per series
holt_winters_states(y, alpha, beta, gamma, m=7) -> (level, trend, season (..., m) for steps 1..m after the end)
holt_winters(y, h, alpha, beta, gamma, m=7)       # additive; seasonal update uses the current level
HW_GRID = ([0.05, 0.1, 0.2, 0.3, 0.5], [0, 0.01, 0.05], [0.05, 0.1, 0.2, 0.4])
fit_holt_winters(y, m=7, grid=HW_GRID, start=None) -> (alpha, beta, gamma), one for the whole stack, by one-step SSE
rolling_origin(y, forecaster, origins, h) -> (forecasts (n_origins, ..., h), actuals)
mae(actual, forecast, axis=None); seasonal_scale(history, m=7); mase(actual, forecast, history, m=7) -> (...,)
mape(actual, forecast) -> percent; inf if a zero actual meets a nonzero forecast
```
