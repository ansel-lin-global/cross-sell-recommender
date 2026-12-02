# ADR 001: Evaluate everything on a synthetic world whose true effects are known

**Status:** Accepted

## Context

This repo trains a cross-category recommender, backtests it offline, and then asks whether
switching an email programme to it changed behaviour. Real logs can only *produce* numbers,
not check them: nobody knows how much a recommendation block truly moved purchases, so there is
no way to tell a correct causal estimate from a biased one.

The world also has to reproduce what makes this problem hard, or every method looks good:

- **Most members never shop online.** They buy offline and show up only as product registrations.
  The recommender is trained on the online minority and served to everyone.
- **Cross-category conversions are rare**, and most would happen anyway. A recommendation can only
  move a small part of them, and only for people who open the email.
- **Popularity and relevance disagree.** The most popular lines are not the best complements for
  most products, so a popularity list can look accurate on raw hit rate while recommending
  things people would have bought regardless.
- **Openers differ from non-openers.** Members who open emails are more active and convert more,
  whatever the email contains.
- **Seasonality coincides with the switch**: the months after the recommender switch are busier
  than the months before it.

## Decision

1. **A seeded generator builds every table** (`cross_sell.world.build_world`). The same seed gives
   byte-identical tables, so every number in the docs can be reproduced.
2. **Three layers with one hazard model.** On-site events (views, carts, checkouts, purchases) for
   the online minority; registrations for all members; and email cohorts. A member who registers
   a main product gets an email 14 days later with five recommendation slots. Every conversion
   hazard is `base[line] × season[month] × activity × (1 + 4 × complement[registered, line])`.
3. **Outcomes use common random numbers.** Each cohort row stores, per line, its natural 30-day
   conversion probability and a fixed uniform draw. `line_outcomes(...)` computes conversion under
   *any* list: a row converts in a line when its draw falls below the probability. Comparing two
   lists on the same rows then differs only where the lists differ, and the true effect of a list
   can be computed exactly.
4. **The exposure effect is a scenario parameter.** Opening the email multiplies the hazard of each
   slot's line by `1 + effect × complement strength`. The `effect` scenario uses `effect = 1.5`.
   The `null` scenario uses `0`, so the outcome does not depend on the list or on opening. Every
   causal method must find the planted effect in one scenario and nothing in the other.
5. **A local stand-in for the incumbent system** (`sql/incumbent.sql`). Members with at least five
   distinct items viewed in the past 30 days get their own most-viewed items. Everyone else gets
   the day's popularity top 5. Most cohort members have little online history, so most get the
   popularity list.
6. **DuckDB is the warehouse.** All tables load into an in-process DuckDB database, and the
   recommender itself is SQL. The repo needs no cloud credentials.

## Consequences

- Conclusions hold for this world only. The hazard model is deliberately simple: no seasonality by
  line, no repeated sends to the same member, no promotions within a month. Any later finding that
  depends on one of these is stated as an assumption.
- The population registrations (used for base rates) and the cohort outcomes come from the same
  hazard model but separate draws. Observed ÷ expected ratios are therefore only meaningful when
  compared between groups, never in absolute terms. Real base rates behave the same way.
- Numbers such as the open rate (~27% of sends), the online share (~35%) and the complement lift (×4) are
  assumptions chosen to be plausible, not estimates.

## Evidence

- `test_same_seed_gives_identical_tables`: reproducibility.
- `test_planted_complements_are_browsed_together`: complements are over-represented in a
  product's browsing (laptop → mouse lift > 1.5); a popular non-complement is not.
- `test_null_scenario_outcomes_ignore_the_list_and_opening` and
  `test_effect_scenario_only_lifts_opened_rows_with_complement_slots`: the planted effect exists
  only where it should.
- `test_incumbent_gives_five_slots_to_every_row`: the stand-in serves every cohort row.
