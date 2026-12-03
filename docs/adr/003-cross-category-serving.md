# ADR 003: Serve cross-category slots through a seed cascade, filtering other lines before ranking

**Status:** Accepted

## Context

Every email gets five recommendation slots. The goal is to sell the *next* category, for example a
mouse or a bag after a laptop, not another laptop. Two constraints make this hard:

- **Most members have no item-level history.** They bought offline, so the only signal is the product
  line they registered. Members who shop online may have a purchase or a recent view. Serving needs an
  ordered set of seeds and a fallback for members with none.
- **About half of a product's nearest neighbours come from its own line.** In this world, 52% of top-10
  neighbours share the seed's line (ADR 002). The naive approach, which takes a seed's top 10
  neighbours and *then* drops same-line items, often leaves zero or one candidate. The member then
  falls through to a weaker seed or to the popularity list.

## Decision

`sql/serve.sql`, called through `serve.serve(con, targets, ServeParams)`:

1. **Use the newest weekly model.** The similarity model is retrained every Monday
   (`serve.train_weekly`). Each row uses the latest model trained on or before its list date, so no
   row sees a model that was trained on its future.
2. **Seed cascade; the first tier with any candidate wins.**
   1. latest purchase (90 days), an item seed
   2. second-latest purchase, an item seed
   3. the registered line, a line seed: the summed scores of all neighbours of that line's items
   4. the other most recent registration, a line seed
   5. latest view (30 days), an item seed

   Purchases come before registrations because they name the exact item. Registrations come before
   views because a registration is a purchase, while a view is only interest.
3. **Filter before ranking.** Candidates must come from a line other than the seed's line and the
   row's registered line. The filter applies to the seed's top 50 neighbours, and the top 5 are taken
   *after* it.
4. **Serving needs more support than training.** A pair is served only with at least 10 shared users;
   training keeps pairs from 3. The serving threshold is swept in ADR 004.
5. **Every row gets exactly five distinct slots.** Missing slots are filled from the day's popularity
   list (views over the previous 7 days), excluding the registered line. Each slot records its source.

## Consequences

- On 10,397 online visitors with no registered line, filtering first gives 98.2% personalised slots,
  against 78.2% for top 10 then filter (demo).
- For email cohorts, the registered-line seed almost always produces candidates. The challenger's
  source mix after the switch is 84.2% registered line and 15.8% purchase (demo). So the order of
  filtering matters most for members who shop online; ADR 004 measures it on accuracy, not only on
  coverage.
- A line seed gives every member with the same registered line the same list for the week. That is a
  deliberate trade: there is no per-member signal to personalise on.
- The 90-day purchase window, the 30-day view window and the tier order are assumptions.

## Evidence

- `test_top_ten_then_filter_falls_back_to_popularity_more_often` (naive baseline in
  `tests/failure_modes.py`).
- `test_no_slot_shares_a_line_with_its_seed_or_the_registered_line` and
  `test_item_seed_candidates_are_never_from_the_seed_line`.
- `test_every_row_gets_five_distinct_slots`.
- `test_rows_use_the_latest_model_trained_on_or_before_their_date`.
