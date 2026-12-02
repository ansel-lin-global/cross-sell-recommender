# ADR 007: Compare both real lists on unexposed members, and decide with a rule written in advance

**Status:** Accepted

## Context

The DiD (ADR 006) answers "did the switch make things worse?" with wide intervals. A sharper
question is which system's list better matches what members do next. Every post-switch cohort row
has both lists: the challenger's, which was sent, and the incumbent's, which it would have received.
Three things can make this comparison wrong:

- **Exposure favours the shipped system.** A member who opened the email saw the challenger's list.
  If seeing it changed what they bought, their outcomes favour the challenger.
- **Raw hit rate favours popular lines.** The incumbent's popularity lists name main products that
  many members buy anyway. Raw hits measure base rates as much as relevance.
- **Re-registrations are not cross-sells.** Popularity lists often name the line the member just
  registered, and second units of it are common. Counting them rewards the wrong behaviour.

Finally, the decision itself needs a rule. Otherwise any mix of significant and non-significant
results can be argued either way after the fact.

## Decision

1. **Primary comparison: unexposed members only** (`head_to_head.comparison_rows`). That means sent
   but not opened, or not sent during the pause. Their outcomes cannot depend on either list. Exposed
   members are reported separately and labelled as biased.
2. **Paired hits on the same members, without the registered line.** A hit for a list means
   converting in one of its lines other than the registered one. Discordant pairs (only the challenger
   hits vs only the incumbent hits) get an exact McNemar test.
3. **Adjusted ratio.** Each system's observed ÷ expected hits, divided by the other's, with a cluster
   bootstrap over registered line × week (2,000 draws). This is the deciding accuracy number.
4. **The rule, fixed in advance** (`decide.decide`): keep the challenger unless the evidence shows it
   is worse. Both systems fill the same slots and can be swapped back at any time, and the challenger
   is already live, so a wrong choice is cheap and proving superiority is not required. "Worse" means
   any one of:
   - the post-switch open-rate interval lies entirely below the pre-switch interval;
   - the DiD upper bound is below 1;
   - the head-to-head upper bound is below 1.

## Evidence from the synthetic world

`effect` scenario (`just demo`):

```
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

`null` scenario, rows that differ:

```
exposed (biased to challenger)          2,058      5.05%     5.64%     72/84     0.379  1.63 (1.29-2.10)
Does seeing the challenger help less?      DiD 1.07 (0.83-1.37)            not worse
decision: keep the challenger
```

1. **Raw accuracy and adjusted accuracy disagree, and adjusted is right.** On raw hits the incumbent
   wins (4.69% vs 3.47%; McNemar p < 0.001 in its favour). After base rates, the challenger's lists
   are 1.65× more accurate (1.45–1.88). In this world the exposure effect depends on how well a
   line complements the registered product (ADR 001), so relevance beyond base rates is what makes
   seeing a list matter. The DiD confirms this in the effect scenario.
2. **Unexposed members give the same answer in both scenarios**, because their outcomes do not depend
   on the list. Both sub-groups (sent but not opened, not sent) agree.
3. **Exposed members are biased exactly when exposure matters**: 2.64 with an effect, 1.63 without
   one. The second is close to the unexposed 1.65.
4. **Counting the registered line erases the difference** (1.00, 0.88–1.14). The incumbent's discordant
   wins rise from 296 to 534; the extra ones are second units of the line just registered.
5. **The rule keeps the challenger in both scenarios.** With an effect, every check points the same
   way. Without one, the DiD is flat (1.07), but nothing shows the challenger is worse, and it is more
   accurate. A test with a harmful DiD (upper bound 0.8) rolls back.

## Consequences

- The head-to-head measures accuracy, not incremental sales. A list can be accurate about purchases
  that would happen anyway. The DiD is the only causal number, and in this design it stays wide.
- The rule is asymmetric on purpose. With a cheap, reversible choice and an incumbent that is no
  longer running, "not worse" is the right bar. A costly or irreversible change would need a
  non-inferiority margin agreed in advance.
- Not modelled: the incumbent's personal recommendations changing day to day (here they are recomputed
  from the same events), and a lag between list date and send date.

## Evidence

- `test_unexposed_outcomes_do_not_depend_on_the_scenario`.
- `test_raw_hit_rate_prefers_the_popularity_heavy_incumbent` and
  `test_after_base_rates_the_challenger_is_more_accurate`.
- `test_counting_the_registered_line_erases_the_challengers_advantage`.
- `test_exposed_members_favour_the_challenger_only_when_seeing_it_matters`.
- `test_primary_comparison_excludes_everyone_who_opened`.
- `test_decision_keeps_the_challenger_in_both_scenarios[effect|null]` and
  `test_decision_rolls_back_when_the_did_shows_harm`.
