# ADR 006: Estimate the switch with an opener vs non-opener difference-in-differences, offset by base rates

**Status:** Accepted

## Context

There was no randomised test (ADR 005), so the effect of the switch has to come from observational
data. Each obvious comparison has a known bias:

- **Before/after.** Openers' hit rate after the switch over before. This attributes everything that
  changed at the switch to the exposure effect. The biggest such change is that the challenger's
  lists name lines the member is more likely to buy *anyway*, because they are complements of the
  registered line. That is accuracy, not an effect of seeing the email. Seasonality also changes
  across the switch.
- **Other email groups as controls.** They are different members, triggered by different rules, and
  have no reason to share a trend.
- **Openers vs non-openers.** Non-openers in the same cohort receive the same system's list but never
  see it, which makes them the closest control available. But openers are more active members and
  convert more whatever the email says, so only the *change* in their advantage is informative.

## Decision

`cross_sell.did`, run on every sent email (`online.send_panel`):

1. **Poisson DiD on the five-slot hit**: `hit ~ opened × post`, with `log(expected hits)` as
   offset. exp(opened:post) is the challenger's exposure effect divided by the incumbent's, after
   each list's base rates are removed. Emails whose slots name no eligible line (expected = 0)
   cannot hit and are dropped.
2. **Cluster-robust standard errors** by registered line × week. Members with the same registered
   line in the same week receive the same line-seeded list, so their outcomes are not independent.
3. **Monthly event study.** The opener/non-opener ratio for each month relative to the last full
   pre-switch month, with a joint Wald test that all pre-switch months equal it. Months are
   correlated because they share the base month, so the test uses the full covariance matrix, not
   a sum of squared z-scores.
4. **Negative control and triple difference.** The same DiD on lines the slots did *not* show checks
   whether openers simply became more active after the switch. Stacking both outcomes gives a DDD
   that nets that out. Both are checks; the DiD is the headline.
5. **Line-mix check.** Before the switch, on lines not shown in the slots, compare openers' advantage
   on accessory lines with their advantage on main lines. The two systems recommend different line
   mixes. If openers' advantage differed by line type, the opener contrast would move at the switch
   even with no exposure effect (ADR 005 records how the synthetic world itself first had this flaw).

## Evidence from the synthetic world

The estimand ("true ratio") is computed exactly from the world's probabilities with common random
numbers. For openers, it is the effect of seeing the slots on expected hits, after the switch
divided by before. `effect` scenario (`just demo`):

```
true ratio in this world          1.65
naive before/after (openers)      2.69
DiD: five-slot hit                         1.71  (1.37-2.14)  p=0.000
DiD: negative control                      0.93  (0.78-1.12)  p=0.463
DDD: hit net of negative control           1.83  (1.35-2.50)  p=0.000
DiD: hit, no base-rate offset              1.94  (1.55-2.44)  p=0.000
Opener advantage, accessory / main lines   0.87  (0.69-1.10)  p=0.240
pre-switch months vs 2025-08: Wald 5.29 on 7 df, p=0.62
  2025-01 before  0.84  (0.51-1.40)
  2025-02 before  1.10  (0.65-1.87)
  2025-03 before  1.22  (0.74-2.03)
  2025-04 before  1.06  (0.70-1.60)
  2025-05 before  0.88  (0.58-1.34)
  2025-06 before  1.24  (0.72-2.11)
  2025-07 before  1.31  (0.82-2.11)
  2025-09 after   1.69  (1.08-2.63)
  2025-10 after   1.07  (0.48-2.40)
  2025-11 after   2.23  (1.53-3.27)
  2025-12 after   1.76  (1.12-2.77)
```

`null` scenario (`just demo --scenario null`), where seeing the slots changes nothing:

```
true ratio in this world          1.00
naive before/after (openers)      1.68
DiD: five-slot hit                         1.07  (0.83-1.37)  p=0.597
DiD: negative control                      0.93  (0.78-1.12)  p=0.463
DDD: hit net of negative control           1.15  (0.83-1.59)  p=0.414
DiD: hit, no base-rate offset              1.21  (0.95-1.56)  p=0.128
Opener advantage, accessory / main lines   0.87  (0.69-1.10)  p=0.240
```

1. **The DiD recovers the truth in both scenarios**: 1.71 against a true 1.65, and 1.07 against a
   true 1.00. Its interval covers the truth both times and excludes 1 only when there is an effect.
2. **Before/after is badly wrong**: 2.69 and 1.68. Under null, it would report a 68% improvement
   that is pure relevance. The challenger names lines these members buy more often, seen or not.
3. **The offset matters.** Without it the estimate drifts upward in both scenarios (1.94 and 1.21),
   because openers' lists differ in base-rate mix from non-openers'. Before the switch, an opened
   email's expected hit is 4.3% against 4.9% for an unopened one, since active members, who open
   more, more often get personal lists.
4. **The checks pass.** The negative control is flat (0.93, interval covers 1), pre-switch months
   show no trend violation (p = 0.62 and 0.44), and openers' advantage is the same for accessory and
   main lines (0.87, 0.69–1.10).

## Consequences

- With this volume, about 19,000 sent emails before the switch and 7,700 after, the event study can
  only detect gross violations: monthly intervals span roughly 0.5 to 2. "No violation found" is
  weak evidence and is stated as such.
- The DDD is noisier than the DiD and, in the effect scenario, further from the truth (1.83). It is a
  robustness check, not a replacement.
- The estimand is the *ratio of exposure effects*, challenger over incumbent. It answers "did the
  switch make things worse?", not "how many extra sales did the challenger make?".
- Not modelled: repeat emails to the same member (outcomes would correlate within member and widen
  intervals), and open tracking errors (image blocking would pull the estimate toward 1).

## Evidence

- `test_did_interval_covers_the_true_ratio[effect|null]` and `test_did_detects_the_planted_effect`.
- `test_naive_before_after_credits_relevance_as_effect[effect|null]`.
- `test_dropping_the_offset_moves_the_estimate_away_from_the_truth[effect|null]`.
- `test_negative_control_shows_no_change_in_opener_activity`.
- `test_pre_switch_months_show_no_trend_violation`.
- `test_opener_advantage_is_the_same_for_accessory_and_main_lines`.
