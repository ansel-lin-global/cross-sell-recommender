# cross-sell-recommender

A cross-category recommender for email, and the evaluation that decides whether to keep it.
Item-based collaborative filtering, written in SQL, picks five products from *other* categories for
each member: a mouse, a bag and a dock for someone who just registered a laptop, not another laptop.
An offline backtest chooses the serving settings. Two quasi-experiments then judge the switch from
an incumbent recommender without a randomised test.

```text
input   member who registered a laptop 14 days ago, no recent online purchase
seed    registered line (tier 3 of 5)
output  dock-01, bag-01, mouse-01, dock-02, bag-02   (most common list for this seed)
judged  bought one of those lines within 30 days, relative to how often members buy them anyway
```

**Stack:** Python 3.12, DuckDB (the recommender and the evaluation cases are SQL), pandas, NumPy,
statsmodels, SciPy. Everything runs locally on a seeded synthetic world. No cloud credentials needed.

## Highlights

- **Evaluation against a known truth.** A seeded synthetic world plants complement structure,
  sparse offline-heavy members, seasonality, more active openers, and an exposure effect that is a
  scenario parameter. Outcomes use common random numbers, so the true effect of any list is computed
  exactly. Every estimator must find the planted effect in one scenario and nothing in the other.
  [ADR 001](docs/adr/001-synthetic-world.md)
- **Similarity that survives heavy users, thin support and bestsellers.** SQL with per-user, per-item,
  per-day event caps, support thresholds and a popularity penalty. A regression test shows one heavy
  user hijacking a neighbour list without the caps.
  [ADR 002](docs/adr/002-similarity-training.md)
- **Filter to other categories *before* ranking.** About half of a product's nearest neighbours share
  its line, so "top 10, then drop same-line" starves the list. A five-tier seed cascade covers members
  with only a registration. Filtering first lifts personalised slots from 78% to 98%.
  [ADR 003](docs/adr/003-cross-category-serving.md)
- **A backtest that does not reward popularity.** Twelve rolling weekly anchors, cross-category ground
  truth, and user-cluster bootstrap intervals. Settings are chosen on *lift* (observed ÷ expected
  hits), because raw hit rate would have picked a more concentrated list that is no more relevant.
  [ADR 004](docs/adr/004-offline-backtest.md)
- **Knowing what a randomised test can and cannot show.** Open rate cannot see the slots. A raw
  slot-hit A/B "finds" an 11% loss when there is no effect at all. The unbiased metric would need
  about 11 months even for the generous planted effect.
  [ADR 005](docs/adr/005-online-metric-and-power.md)
- **Quasi-experiments that recover the truth.** An opener vs non-opener Poisson DiD with a base-rate
  offset, cluster-robust errors, an event-study pre-trend test, a negative control and a line-mix
  check. It estimates 1.71 for a true 1.65 and 1.07 for a true 1.00; before/after says 2.69 and 1.68.
  A head-to-head of both real lists on unexposed members, plus a decision rule written in advance,
  settles the switch. [ADR 006](docs/adr/006-difference-in-differences.md),
  [ADR 007](docs/adr/007-head-to-head-and-decision.md)

Each ADR states the problem, the decision, its consequences, and the tests that back it:
[`docs/adr/`](docs/adr/).

## Architecture

```mermaid
flowchart LR
    W[world.py<br/>synthetic events, registrations,<br/>email cohorts] --> DB[(DuckDB)]
    DB --> T[train_similarity.sql<br/>weekly item-item model]
    T --> S[serve.sql<br/>seed cascade, cross-line slots]
    DB --> I[incumbent.sql<br/>personal or popular list]
    S --> OFF[offline.py<br/>rolling backtest]
    S --> ON[online.py<br/>what was sent, slot hits,<br/>expected hits]
    I --> ON
    ON --> DID[did.py<br/>opener vs non-opener DiD]
    ON --> H2H[head_to_head.py<br/>both lists, unexposed members]
    ON --> AB[ab_design.py<br/>power, true lifts]
    DID --> DEC[decide.py<br/>pre-registered rule]
    H2H --> DEC
```

| Module | Role |
|---|---|
| `world.py`, `catalogue.py`, `config.py` | Seeded synthetic world and the `effect` / `null` scenarios |
| `db.py` | DuckDB loader and packaged-SQL runner |
| `sql/train_similarity.sql`, `train.py` | Item-item similarity with caps, thresholds and popularity penalty |
| `sql/serve.sql`, `serve.py` | Weekly retraining and five-slot cross-category serving |
| `sql/incumbent.sql` | Stand-in for the system the challenger replaces |
| `sql/offline_cases.sql`, `offline.py` | Rolling-origin backtest, lift, user-cluster bootstrap |
| `online.py` | Live slots, base rates, expected hits, send panel, open-rate guardrail |
| `power.py`, `ab_design.py` | Sample size and exact true lifts of a hypothetical A/B |
| `did.py` | DiD, event study, negative control, DDD, line-mix check, exact estimand |
| `head_to_head.py`, `decide.py` | Paired list comparison and the decision rule |

## Quick start

```bash
uv sync
just demo                     # full pipeline, effect scenario (~30 s)
just demo --scenario null     # same world, no exposure effect
just backtest                 # offline variant sweep behind ADR 004 (~1 min)
just check                    # ruff, format check, pytest
```

## Demo

Excerpts from `just demo` (effect scenario). `tests/test_readme.py` checks that each block appears
verbatim in a fresh run.

```text
== Offline backtest (12 weekly anchors, 2025-04-07 to 2025-06-23)
variant     coverage  hit rate   lift  lift 95% CI
popular         0.0%     17.0%   7.4x  7.0-7.9
naive          96.0%     17.7%  12.1x  11.4-12.8
default       100.0%     20.3%  17.7x  16.7-18.6
```

```text
== Did the switch make things worse? Opener vs non-opener DiD
true ratio in this world          1.65
naive before/after (openers)      2.69
DiD: five-slot hit                         1.71  (1.37-2.14)  p=0.000
DiD: negative control                      0.93  (0.78-1.12)  p=0.463
DDD: hit net of negative control           1.83  (1.35-2.50)  p=0.000
DiD: hit, no base-rate offset              1.94  (1.55-2.44)  p=0.000
Opener advantage, accessory / main lines   0.87  (0.69-1.10)  p=0.240
pre-switch months vs 2025-08: Wald 5.29 on 7 df, p=0.62
```

```text
== Which list is more accurate? Both lists, same members, after the switch
members                                     n challenger incumbent  only C/I McNemar p  adjusted ratio
unexposed (primary)                     7,974      3.47%     4.69%   199/296     0.000  1.65 (1.45-1.88)
  sent, not opened                      5,661      3.55%     4.75%   144/212     0.000  1.59 (1.36-1.87)
  not sent                              2,313      3.29%     4.54%     55/84     0.017  1.83 (1.46-2.27)
exposed (biased to challenger)          2,058     10.06%     6.90%    143/78     0.000  2.64 (2.15-3.30)
unexposed, counting registered line     7,974      3.47%     7.73%   195/534     0.000  1.00 (0.88-1.14)

== Decision rule: keep the challenger unless the evidence shows it is worse
Did the rollout break the email?           open rate 27.5% -> 26.7%        not worse
Does seeing the challenger help less?      DiD 1.71 (1.37-2.14)            not worse
Are the challenger's lists less accurate?  head-to-head 1.65 (1.45-1.88)   not worse
decision: keep the challenger
```

The same run with `--scenario null` estimates the DiD at 1.07 (0.83–1.37) against a true 1.00 and
still keeps the challenger: nothing shows it is worse, and its lists are more accurate.

## Engineering

- **Reproducible.** One seed builds every table, and the same seed gives identical tables (tested).
  `uv.lock` pins dependencies; `.python-version` pins Python.
- **Tests at three levels.** SQL behaviour on hand-built tables (heavy user, leakage, thresholds);
  properties on a small world (cross-line slots, five distinct slots, null-scenario isolation); and
  estimator checks on the full-size world (interval coverage of the exact truth in both scenarios).
  Naive approaches live in `tests/failure_modes.py` as regression baselines.
- **CI** runs ruff, the format check, pytest, and the demo in both scenarios, and fails on any
  stderr output. Warnings are errors in pytest.

## Project layout

```text
src/cross_sell/       package (see Architecture)
src/cross_sell/sql/   recommender and evaluation SQL
scripts/backtest.py   offline variant sweep
tests/                unit, property and estimator tests
docs/adr/             design decisions with evidence
```

## Scope

Not included: a front end, scheduling and delivery to an email platform, a real warehouse connection,
repeat emails to the same member, open-tracking errors, and per-line seasonality. The synthetic world
fixes the structure that the methods are tested against. Conclusions about real data would need the
same checks run on that data.
