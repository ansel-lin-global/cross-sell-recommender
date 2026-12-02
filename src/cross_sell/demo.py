"""End-to-end run on the synthetic world: ``python -m cross_sell.demo``."""

from __future__ import annotations

import argparse

from cross_sell import db
from cross_sell.config import SCENARIOS, WorldConfig
from cross_sell.world import build_world, line_outcomes


def _header(title: str) -> None:
    print(f"\n== {title}")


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
    online = world.users["online"]
    print(f"members              {len(world.users):>9,}")
    print(f"shop online          {online.mean():>9.1%}")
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

    outcomes = line_outcomes(
        cohort, world.cohort_lines, incumbent, world.items, SCENARIOS[args.scenario]
    ).merge(cohort[["row_id", "registered_line"]], on="row_id")
    cross = outcomes[outcomes["line"] != outcomes["registered_line"]]
    _header("Cross-line conversion within 30 days")
    print(f"any other line       {cross.groupby('row_id')['converted'].any().mean():>9.2%}")
    slot_hit = cross[cross["in_slots"]].groupby("row_id")["converted"].any()
    print(
        f"a slot's line        {slot_hit.reindex(cohort['row_id'], fill_value=False).mean():>9.2%}"
    )


if __name__ == "__main__":
    main()
