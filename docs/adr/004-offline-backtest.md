# ADR 004: Choose serving settings on a rolling-origin backtest, and adjust hit rate for popularity

**Status:** Accepted

## Context

Offline, the question is which serving settings recommend what members buy next. Three things make
the naive answer wrong:

- **One split is noise.** Only 1,124–1,436 seeded users per week buy something in another line
  within 30 days. The default's hit rate ranges from 18.4% to 23.2% across the 12 weekly splits,
  a wider spread than most differences between settings.
- **The ground truth has to be a cross-sell.** A later purchase in the seed's own line is not the
  goal, so it must not count as a hit.
- **Raw hit rate rewards popularity.** A list of bestsellers hits often because people buy
  bestsellers anyway. A setting can raise hit rate just by moving slots onto popular items. That is
  not better relevance, and online it would mostly be credit for purchases that happen regardless.

## Decision

1. **Twelve weekly anchors** (`offline.ANCHORS`, Mondays from 2025-04-07 to 2025-06-23). For each
   anchor: retrain on the 90 days before it, serve every online user with a seed, and score against
   their purchases in the following 30 days. The last test window ends before the switch date, so the
   evaluated recommender never influenced the behaviour it is scored on.
2. **Ground truth** (`sql/offline_cases.sql`): items bought in the horizon from a line other than the
   user's primary seed line (latest purchase, else latest view).
3. **Metrics.** Coverage (share of seeded users with at least one personalised slot); hit rate,
   recall and NDCG@5 among users with any ground truth; head share (share of slots on the 20
   most-viewed items); and **lift**, which is observed hits ÷ expected hits. The expected hit of a
   list is the chance of hitting it by buying each item at its population rate among that anchor's
   seeded users. Lift is the same idea as the base-rate adjustment used online (ADR 005).
4. **Intervals resample users, not anchors.** Weekly anchors with a 30-day horizon reuse the same
   users, so treating anchors as independent understates the noise. The bootstrap resamples users
   together with all their anchors (2,000 draws). Variants are compared as paired differences on the
   same users.
5. **Decision rule.** A setting changes only if it beats the default on lift. Raw hit rate alone is
   not enough. Based on the table below, the defaults stay: filter before ranking, top 50 candidates,
   10 co-users to serve, `alpha = 0.5`.

## Backtest

Output of `just backtest`, pasted unchanged:

12 anchors, 1,124-1,436 evaluated users per anchor, 15,127 user-anchors

| variant     | description                           | coverage   | head_share   | hit_rate   |   recall |   ndcg | lift   | hit_95ci      | lift_95ci   |
|:------------|:--------------------------------------|:-----------|:-------------|:-----------|---------:|-------:|:-------|:--------------|:------------|
| popular     | popularity top 5 only                 | 0.0%       | 100.0%       | 17.0%      |    0.152 |  0.100 | 7.4x   | 16.0% – 18.1% | 7.0 – 7.9   |
| naive       | top 10, then drop same-line           | 96.0%      | 70.7%        | 17.7%      |    0.162 |  0.112 | 12.1x  | 16.6% – 18.7% | 11.4 – 12.8 |
| default     | drop same-line, then top 5 of 50      | 100.0%     | 60.5%        | 20.3%      |    0.187 |  0.125 | 17.7x  | 19.1% – 21.4% | 16.7 – 18.6 |
| co_users_5  | default, serve pairs from 5 co-users  | 100.0%     | 57.1%        | 19.1%      |    0.176 |  0.117 | 17.7x  | 18.0% – 20.2% | 16.8 – 18.7 |
| co_users_20 | default, serve pairs from 20 co-users | 99.9%      | 64.8%        | 21.5%      |    0.198 |  0.134 | 17.4x  | 20.3% – 22.6% | 16.5 – 18.3 |
| co_users_40 | default, serve pairs from 40 co-users | 99.7%      | 69.1%        | 22.6%      |    0.208 |  0.143 | 17.2x  | 21.4% – 23.8% | 16.3 – 18.1 |
| depth_200   | default, candidates from top 200      | 100.0%     | 60.4%        | 20.2%      |    0.186 |  0.125 | 17.7x  | 19.1% – 21.3% | 16.7 – 18.7 |
| alpha_0     | default, no popularity penalty        | 100.0%     | 63.8%        | 21.2%      |    0.195 |  0.134 | 17.5x  | 20.0% – 22.3% | 16.6 – 18.5 |
| alpha_1     | default, full popularity penalty      | 100.0%     | 55.6%        | 19.0%      |    0.175 |  0.115 | 17.9x  | 17.9% – 20.1% | 16.9 – 18.9 |

Paired against default (hit-rate difference, same users):

| variant | diff | 95% CI | anchors above default |
|---|---|---|---|
| popular | -3.3% | -4.5% – -2.1% | 0/12 |
| naive | -2.6% | -3.2% – -1.9% | 0/12 |
| co_users_5 | -1.1% | -1.4% – -0.9% | 0/12 |
| co_users_20 | +1.2% | +0.9% – +1.5% | 12/12 |
| co_users_40 | +2.3% | +1.8% – +2.8% | 12/12 |
| depth_200 | -0.0% | -0.1% – +0.0% | 5/12 |
| alpha_0 | +0.9% | +0.7% – +1.2% | 12/12 |
| alpha_1 | -1.3% | -1.5% – -1.0% | 0/12 |

Reading the table:

1. **Filtering before ranking is the one setting the data settles.** It beats top-10-then-filter by
   2.6 points of hit rate on every one of the 12 anchors. Its lift (17.7×) sits well above naive
   (12.1×), with intervals that do not overlap. On lift, both beat the popularity list (7.4×). On raw hit
   rate, naive and popularity are within each other's intervals.
2. **Stricter thresholds and a weaker penalty raise hit rate by recommending more popular items.**
   Serving only pairs with 40 co-users gains 2.3 points of hit rate on 12/12 anchors. It also moves
   head share from 60.5% to 69.1%, and its lift (17.2×) is slightly *lower* than the default's.
   Dropping the popularity penalty (`alpha_0`) does the same on a smaller scale. All co-user and
   alpha variants have lift between 17.2× and 17.9×, with overlapping intervals. This data cannot
   tell them apart on relevance.
3. **Candidate depth does not matter past 50.** Depth 200 is identical to the default within 0.1
   points.

## Consequences

- Choosing on raw hit rate would have picked 40 co-users and `alpha = 0`, a more concentrated list
  that is no more relevant. That is why lift is the deciding metric.
- Offline accuracy is necessary but not sufficient: a hit can be a purchase that would have happened
  anyway. Whether the recommender changes behaviour is measured online (ADRs 005–007).
- The population is online shoppers, while the email cohort is mostly offline buyers served from
  their registered line. The backtest validates the similarity model and the serving order, not the
  exact lists the cohort receives. ADR 007 compares those lists directly.
- The 20-item head, the 30-day horizon and the primary-seed rule are assumptions.

## Evidence

- `test_ground_truth_never_shares_the_primary_seed_line`.
- `test_no_event_on_or_after_the_anchor_changes_what_is_served`: deleting every event and
  registration from the anchor onward leaves the served slots unchanged.
- `test_filter_first_beats_naive_after_adjusting_for_popularity`.
- `test_expected_hits_match_a_hand_worked_list`.
- `test_every_seeded_user_is_scored_once_per_variant_and_anchor`.
