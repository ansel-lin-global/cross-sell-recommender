"""End-to-end run on the synthetic world: ``python -m cross_sell.demo``."""

from __future__ import annotations

import argparse
from datetime import timedelta

import pandas as pd

from cross_sell import ab_design, db, decide, did, head_to_head, offline, online, power
from cross_sell.config import SCENARIOS, WorldConfig
from cross_sell.serve import ServeParams, mondays, serve, train_weekly
from cross_sell.train import TrainParams, train_similarity
from cross_sell.world import build_world


def _header(title: str) -> None:
    print(f"\n== {title}")


def _visitors(world, day):
    """Users with on-site events in the 90 days before ``day``, as serving targets."""
    events = world.events
    recent = events[(events["event_date"] < day) & (events["event_date"] >= day - timedelta(90))]
    users = recent["user_id"].unique()
    return pd.DataFrame(
        {"row_id": range(len(users)), "user_id": users, "list_date": day, "registered_line": None}
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="effect")
    parser.add_argument("--users", type=int, default=WorldConfig().n_users)
    args = parser.parse_args(argv)

    config = WorldConfig().with_scale(args.users)
    world = build_world(config)
    con = db.connect()
    db.load_world(con, world)

    _header(f"World (seed {config.seed}, scenario '{args.scenario}')")
    shoppers = world.users["online"]
    print(f"members              {len(world.users):>9,}")
    print(f"shop online          {shoppers.mean():>9.1%}")
    for kind, n in world.events["event_type"].value_counts().items():
        print(f"{kind + ' events':<20} {n:>9,}")
    print(f"registrations        {len(world.registrations):>9,}")
    cohort = world.cohort
    print(f"email list rows      {len(cohort):>9,}")
    print(f"  sent               {cohort['sent'].mean():>9.1%}")
    print(f"  opened (of sent)   {cohort.loc[cohort['sent'], 'opened'].mean():>9.1%}")

    incumbent = db.run_sql(con, "incumbent")
    _header("Incumbent lists")
    share = incumbent.drop_duplicates("row_id")["source"].value_counts(normalize=True)
    for source, value in share.sort_index().items():
        print(f"{source:<20} {value:>9.1%}")

    params = TrainParams()
    sim = train_similarity(con, config.switch, params)
    line = world.items.set_index("item_id")["line"]
    sim = sim.assign(seed_line=sim["seed_item"].map(line), rec_line=sim["rec_item"].map(line))
    _header(f"Item-item similarity (trained on {params.window_days} days before {config.switch})")
    print(f"seed items           {sim['seed_item'].nunique():>9,}")
    print(f"neighbour pairs      {len(sim):>9,}")
    top10 = sim[sim["rank"] <= 10]
    print(f"top-10 same line     {(top10['seed_line'] == top10['rec_line']).mean():>9.1%}")
    laptop = sim[(sim["seed_line"] == "laptop") & (sim["rec_line"] != "laptop")]
    leaders = ", ".join(laptop["rec_line"].value_counts().index[:3])
    print(f"laptop -> other lines: {leaders}")

    train_weekly(con, mondays(config.start, config.start + timedelta(days=config.days - 1)))
    after = cohort[cohort["list_date"] >= config.switch]
    challenger = serve(con, after)
    _header(f"Challenger lists ({len(after):,} rows from {config.switch})")
    first = challenger.drop_duplicates("row_id")["source"].value_counts(normalize=True)
    for source, value in first.items():
        print(f"{source:<20} {value:>9.1%}")
    visitors = _visitors(world, config.switch)
    _header(f"Serving order on {len(visitors):,} online visitors (no registered line)")
    for label, params in (
        ("top 10, then filter", ServeParams(candidate_depth=10)),
        ("filter, then top 5", ServeParams()),
    ):
        slots = serve(con, visitors, params)
        print(f"{label:<20} {(slots['source'] != 'popular').mean():>9.1%} personalised slots")

    variants = tuple(v for v in offline.VARIANTS if v.name in {"popular", "naive", "default"})
    summary = offline.summarize(offline.backtest(con, variants)).set_index("variant")
    first, last = offline.ANCHORS[0], offline.ANCHORS[-1]
    _header(f"Offline backtest ({len(offline.ANCHORS)} weekly anchors, {first} to {last})")
    print(f"{'variant':<10} {'coverage':>9} {'hit rate':>9} {'lift':>6}  lift 95% CI")
    for name, row in summary.iterrows():
        print(
            f"{name:<10} {row.coverage:>9.1%} {row.hit_rate:>9.1%} {row.lift:>5.1f}x"
            f"  {row.lift_lo:.1f}-{row.lift_hi:.1f}"
        )

    effect = SCENARIOS[args.scenario]
    live = online.live_slots(con, world)
    panel = online.send_panel(world, live, effect)
    guard = online.open_rates(panel)
    _header("Open rate (guardrail: opening happens before the slots are seen)")
    for post, row in guard.iterrows():
        label = "after switch" if post else "before switch"
        print(
            f"{label:<20} {row['mean']:>9.1%}  ({row.lo:.1%}-{row.hi:.1%}, {int(row['size']):,} sends)"
        )

    pre = panel[~panel["post"]]
    opened = pre[pre["opened"]]
    baselines = {
        "five-slot hit": opened["hit"].mean(),
        "any cross-line": opened["any_cross"].mean(),
    }
    days = (config.switch - cohort["list_date"].min()).days
    per_day = len(opened) / days
    _header(f"A randomised test ({per_day:.1f} opened sends/day before the switch)")
    print(f"{'true lift for openers':<27} {'incumbent':>9} {'challenger':>10} {'lift':>7}")
    lifts = ab_design.true_lifts(con, world, effect)
    for t in lifts:
        print(f"{t.metric:<27} {t.incumbent:>9.2%} {t.challenger:>10.2%} {t.lift:>+7.1%}")
    print("months to detect a lift (80% power, two-sided 5%):")
    print(f"{'lift':<6} " + " ".join(f"{m + f' ({b:.1%})':>22}" for m, b in baselines.items()))
    for _, row in ab_design.power_table(baselines, per_day).iterrows():
        print(f"{row.lift:<+6.0%} " + " ".join(f"{row[m]:>22.1f}" for m in baselines))
    true_any = next(t for t in lifts if t.metric == "any cross-line conversion")
    if true_any.lift > 0:
        n = power.required_per_arm(baselines["any cross-line"], true_any.lift)
        months = power.months_needed(n, per_day)
        print(f"at the true any-line lift ({true_any.lift:+.1%}): {months:.1f} months")

    _header("Did the switch make things worse? Opener vs non-opener DiD")
    print(f"true ratio in this world        {did.true_ratio(world, live, effect):>6.2f}")
    print(f"naive before/after (openers)    {did.naive_before_after(panel):>6.2f}")
    estimates = [
        did.did(panel),
        did.did(panel, "control", "control_expected", label="DiD: negative control"),
        did.triple_difference(panel),
        did.did(panel, offset=False, label="DiD: hit, no base-rate offset"),
        did.opener_advantage_by_line_kind(world, live),
    ]
    for est in estimates:
        print(f"{est.label:<41} {est.ratio:>5.2f}  ({est.lo:.2f}-{est.hi:.2f})  p={est.p:.3f}")
    study = did.event_study(panel)
    print(
        f"pre-switch months vs {study.base_month}: Wald {study.wald:.2f} on {study.df} df, "
        f"p={study.p:.2f}"
    )
    for _, row in study.table.iterrows():
        tag = "after" if row.post else "before"
        print(f"  {row.month} {tag:<6} {row.ratio:>5.2f}  ({row.lo:.2f}-{row.hi:.2f})")

    rows = head_to_head.comparison_rows(con, world, live, effect)
    results = head_to_head.summary(rows)
    _header("Which list is more accurate? Both lists, same members, after the switch")
    print(
        f"{'members':<38} {'n':>6} {'challenger':>10} {'incumbent':>9} {'only C/I':>9}"
        f" {'McNemar p':>9}  adjusted ratio"
    )
    for r in results:
        print(
            f"{r.label:<38} {r.n:>6,} {r.hit_challenger:>10.2%} {r.hit_incumbent:>9.2%}"
            f" {f'{r.only_challenger}/{r.only_incumbent}':>9} {r.mcnemar_p:>9.3f}"
            f"  {r.lift_ratio:.2f} ({r.lo:.2f}-{r.hi:.2f})"
        )

    decision, checks = decide.decide(guard, estimates[0], results[0])
    _header("Decision rule: keep the challenger unless the evidence shows it is worse")
    for c in checks:
        print(f"{c.question:<42} {c.evidence:<31} {'WORSE' if c.worse else 'not worse'}")
    print(f"decision: {decision}")


if __name__ == "__main__":
    main()
