"""Offline variant sweep behind ADR 004: ``just backtest``."""

from __future__ import annotations

from cross_sell import db, offline
from cross_sell.world import build_world


def main() -> None:
    con = db.connect()
    db.load_world(con, build_world())
    results = offline.backtest(con)
    evaluated = results[results["variant"] == "default"].groupby("anchor")["evaluated"].sum()
    print(
        f"{len(offline.ANCHORS)} anchors, {evaluated.min():,}-{evaluated.max():,} evaluated "
        f"users per anchor, {evaluated.sum():,} user-anchors\n"
    )
    summary = offline.summarize(results)
    variants = {v.name: v.description for v in offline.VARIANTS}
    summary.insert(1, "description", summary["variant"].map(variants))
    pct = ["coverage", "head_share", "hit_rate", "hit_lo", "hit_hi"]
    table = summary.assign(**{c: summary[c].map("{:.1%}".format) for c in pct})
    table["hit_95ci"] = table["hit_lo"] + " – " + table["hit_hi"]
    table["lift"] = summary["lift"].map("{:.1f}x".format)
    table["lift_95ci"] = summary.apply(lambda r: f"{r.lift_lo:.1f} – {r.lift_hi:.1f}", axis=1)
    table = table.drop(columns=["hit_lo", "hit_hi", "lift_lo", "lift_hi"])
    print(table.to_markdown(index=False, floatfmt=".3f"))

    print("\nPaired against default (hit-rate difference, same users):\n")
    rows = []
    for name in variants:
        if name == "default":
            continue
        p = offline.paired(results, name, "default")
        rows.append(
            f"| {name} | {p['diff']:+.1%} | {p['lo']:+.1%} – {p['hi']:+.1%} "
            f"| {p['anchors_won']}/{p['anchors']} |"
        )
    print("| variant | diff | 95% CI | anchors above default |\n|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
