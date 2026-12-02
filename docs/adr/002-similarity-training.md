# ADR 002: Train item-item similarity in SQL with daily caps, support thresholds and a popularity penalty

**Status:** Accepted

## Context

The recommender is item-based collaborative filtering on implicit on-site events. It runs as one
SQL statement in the warehouse (DuckDB here), so it can be scheduled next to the data with no
model-serving infrastructure. Plain cosine similarity on raw event counts fails in three ways:

- **One heavy user can dominate a pair.** Someone who reloads two product pages a hundred times in
  a day gives those items huge weights. Cosine normalisation does not help, because that user then
  dominates both item norms, and the pair looks almost identical.
- **Thin support looks confident.** Two items that share two users can get a cosine near 1.
- **Popular items become everyone's neighbour.** A bestseller co-occurs with everything, so it shows
  up in most neighbour lists, and recommendations collapse toward the bestseller list.

## Decision

`sql/train_similarity.sql`, called through `train.train_similarity(con, train_end, TrainParams)`:

1. **Window.** Train on the 90 days before `train_end`. Events on or after `train_end` are never read,
   which the offline backtest relies on.
2. **Cap each event type per user, item and day.** Purchases count up to 3 times; views, carts and
   checkouts once.
3. **Weight event types by intent**: view 1, add-to-cart 4, checkout 6, purchase 10.
4. **Keep each user's 20 strongest items**, so a user who browsed the whole catalogue does not add a
   pair for every combination.
5. **Support thresholds.** Drop items with fewer than 5 users and pairs with fewer than 3 shared users.
6. **Popularity penalty.** `score = cosine / (1 + ln(1 + popularity))^alpha`, where popularity is the
   number of users of the recommended item in the window. `alpha = 0.5` by default. Keep the top 50
   neighbours per seed.

The weights, the caps and the thresholds are assumptions, not fitted values. `alpha` and the
serving-time co-user threshold are swept in the offline backtest (ADR 004).

## Consequences

- Training on the full synthetic world takes well under a second. The cost is the self-join over
  users' kept items, which the per-user cap of 20 items bounds.
- In this world, about half of an item's nearest neighbours come from its own line: 52% of top-10
  neighbours share the seed's line (demo output). Serving cross-category recommendations therefore
  has to filter before taking the top N (ADR 003), not after.
- The penalty has a modest effect on concentration. The bestseller appears in the top 10 of 118
  out of 360 neighbour lists at `alpha = 0`, 109 at `alpha = 0.5` and 99 at `alpha = 1`. Whether the
  penalty helps accuracy is a separate question, answered in ADR 004.
- Similarity is symmetric before the penalty, but the penalty makes scores asymmetric: popular items
  are pushed down as recommendations, not as seeds.

## Evidence

- `test_uncapped_counts_let_one_heavy_user_pick_the_top_neighbour` (naive baseline in
  `tests/failure_modes.py`) and `test_daily_caps_restore_the_neighbour_many_users_share`.
- `test_pairs_below_the_co_user_threshold_never_appear`.
- `test_training_ignores_events_on_or_after_train_end`.
- `test_popularity_penalty_stops_the_bestseller_dominating`.
- `test_planted_complements_lead_the_cross_line_neighbours`: on the synthetic world, a laptop's top
  cross-line neighbours come from the three planted strongest complements (mouse, bag, dock).
