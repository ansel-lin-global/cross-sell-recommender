# ADR 005: Measure the recommender with base-rate-adjusted slot hits, keep open rate as a guardrail, and do not run a randomised test

**Status:** Accepted

## Context

The email programme switched from the incumbent lists to the challenger's on 2025-09-01. The two
systems change only the five recommendation slots at the bottom of the email. Subject line, preview
and body stay the same. The question is which outcome can show a difference, and whether a
randomised test is worth running.

- **Open rate cannot measure the slots.** A member opens the email before seeing them. In a
  randomised test where only the slots differ, both arms open at the same rate by construction.
- **Raw slot hits reward recommending what people buy anyway.** A "five-slot hit" means converting
  within 30 days in a line shown in the slots, other than the line just registered. That is where a
  recommendation's effect concentrates. But a list of popular lines hits more often whether or not
  anyone looks at it.
- **The outcome is sparse.** About 6% of opened emails have a five-slot hit, and about 23 emails a
  day are opened.

## Decision

1. **Primary outcome: the five-slot hit, compared against its expected value** (`online.send_panel`).
   - The registered line is excluded: buying a second unit of it is not a cross-sell.
   - The expected hit is the chance of converting in at least one distinct slot line at that month's
     population rate (`online.expected_hits`). Rates are the share of all members registering each
     line in the month (`online.base_rates`).
   - All comparisons use observed ÷ expected, so a list is not credited for recommending lines that
     are popular anyway.
2. **Open rate is a guardrail only** (`online.open_rates`). If it does not move at the switch, the
   rollout did not break the email, and it did not change *who* opens. ADR 006 relies on the second
   point, because it uses openers and non-openers as treatment and control.
3. **Any cross-line conversion is the unbiased metric for a randomised test.** It counts conversion in
   any line other than the registered one, so it does not depend on which lines the list names.
4. **No randomised test.** It would take too long for an effect this size; see the power table and
   the reasoning below.

## Evidence from the synthetic world

Demo output (`just demo`, `effect` scenario):

```
== Open rate (guardrail: opening happens before the slots are seen)
before switch            27.5%  (26.9%-28.1%, 18,780 sends)
after switch             26.7%  (25.7%-27.6%, 7,719 sends)

== A randomised test (22.6 opened sends/day before the switch)
true lift for openers       incumbent challenger    lift
five-slot hit                   7.55%     10.37%  +37.4%
any cross-line conversion      18.97%     21.92%  +15.5%
months to detect a lift (80% power, two-sided 5%):
lift     five-slot hit (6.4%) any cross-line (15.9%)
+10%                     69.7                   25.2
+20%                     18.2                    6.5
+30%                      8.4                    3.0
+50%                      3.3                    1.1
at the true any-line lift (+15.5%): 10.7 months
```

The "true lift" rows are exact expectations for post-switch openers, computed from the world's
conversion probabilities as if every opener had seen one system's list. The `null` scenario (no
exposure effect at all) gives:

```
five-slot hit                   5.67%      5.04%  -11.2%
any cross-line conversion      17.40%     17.40%   +0.0%
```

1. **Five-slot hit is not a valid A/B metric on its own.** With zero causal effect, it still shows the
   challenger 11% *worse*: the incumbent's popularity lists name main-product lines that members
   often buy for the first time anyway. Any cross-line conversion is exactly equal across arms, as it
   should be.
2. **The unbiased metric is slow.** Even the planted effect, which is generous (+15.5% on any
   cross-line conversion), needs about 11 months of every opened email split across two arms.
   Halving the lift roughly quadruples the duration, so plausible real effects of +5–10% would need
   several years. By then the model, the catalogue and the season would all have changed.
3. **The cost of a wrong choice is low.** Both systems fill the same five slots and can be swapped
   back at any time.

## Consequences

- The question becomes "did the switch make things worse?" and "which list is more accurate?", not
  "how much revenue does the challenger add". ADR 006 answers the first with a quasi-experiment on
  the five-slot hit. Within a period, openers and non-openers get lists from the same system, so most
  of the accuracy difference between systems cancels. The rest (openers more often get personal
  lists) is absorbed by the expected-hit offset. ADR 007 answers the second.
- Observed ÷ expected is only meaningful as a ratio between groups. Population rates include
  inactive members, so the absolute level means nothing.
- Building the expected-hit check surfaced two inconsistencies in the synthetic world, both fixed:
  1. Cohort members could not buy a second *main* product for the first time, while population rates
     included such purchases.
  2. That first-time hazard was not scaled by member activity. Openers are more active, so their
     advantage applied to accessory lines but not to main lines. A difference-in-differences across
     the switch from main-heavy to accessory-heavy lists then found an "effect" in the null scenario.

  The real-data version of the second point is a genuine threat: if openers' advantage differs by
  line type, the opener contrast changes whenever the list's line mix changes. ADR 006 checks for it.

## Evidence

- `test_open_rate_cannot_tell_two_lists_apart`.
- `test_five_slot_hit_in_a_randomised_test_rewards_accuracy_not_effect`.
- `test_expected_hit_matches_a_hand_worked_row`.
- `test_negative_control_never_includes_a_slot_line`.
- `test_sample_size_matches_textbook_values`: 8,158 per arm for 5% → 6%, 686 for 10% → 15%.
- `test_live_slots_switch_systems_on_the_switch_date`.
