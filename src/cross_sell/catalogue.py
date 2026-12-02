"""Product lines, their complement structure, and items."""

from __future__ import annotations

import numpy as np
import pandas as pd

# (line, kind, daily hazard of buying/registering it for an average member)
LINES: tuple[tuple[str, str, float], ...] = (
    ("laptop", "main", 2.0e-4),
    ("desktop", "main", 1.0e-4),
    ("phone", "main", 2.5e-4),
    ("tablet", "main", 0.8e-4),
    ("mouse", "accessory", 1.2e-4),
    ("keyboard", "accessory", 0.8e-4),
    ("monitor", "accessory", 2.2e-4),
    ("headset", "accessory", 1.0e-4),
    ("bag", "accessory", 0.5e-4),
    ("dock", "accessory", 0.4e-4),
    ("charger", "accessory", 0.9e-4),
    ("router", "accessory", 2.4e-4),
)

# Complement strength in [0, 1] from a main line to another line. Anything not
# listed is 0. Note that the two most popular accessories (monitor, router) are weak
# or absent complements for most main lines: popularity and relevance disagree.
COMPLEMENTS: dict[str, dict[str, float]] = {
    "laptop": {"mouse": 0.9, "bag": 0.8, "dock": 0.7, "headset": 0.4, "keyboard": 0.3},
    "desktop": {"monitor": 0.9, "keyboard": 0.9, "mouse": 0.8, "headset": 0.5},
    "phone": {"charger": 0.9, "headset": 0.8, "tablet": 0.2},
    "tablet": {"keyboard": 0.7, "charger": 0.6, "headset": 0.4, "bag": 0.4},
}

ITEMS_PER_LINE = {"main": 40, "accessory": 25}
ZIPF_EXPONENT = 1.1


def line_names() -> list[str]:
    return [name for name, _, _ in LINES]


def main_lines() -> list[str]:
    return [name for name, kind, _ in LINES if kind == "main"]


def lines_frame() -> pd.DataFrame:
    return pd.DataFrame(LINES, columns=["line", "kind", "base_hazard"])


def complement_matrix() -> np.ndarray:
    """Square matrix C[seed_line, line] over all lines, in LINES order."""
    names = line_names()
    index = {name: i for i, name in enumerate(names)}
    c = np.zeros((len(names), len(names)))
    for seed, targets in COMPLEMENTS.items():
        for target, strength in targets.items():
            c[index[seed], index[target]] = strength
    return c


def complements_frame() -> pd.DataFrame:
    rows = [
        (seed, target, strength)
        for seed, targets in COMPLEMENTS.items()
        for target, strength in targets.items()
    ]
    return pd.DataFrame(rows, columns=["seed_line", "line", "strength"])


def items_frame() -> pd.DataFrame:
    """Items with a Zipf popularity weight within their line."""
    rows = []
    for name, kind, _ in LINES:
        n = ITEMS_PER_LINE[kind]
        weights = 1.0 / np.arange(1, n + 1) ** ZIPF_EXPONENT
        weights /= weights.sum()
        rows += [(f"{name}-{k + 1:02d}", name, w) for k, w in enumerate(weights)]
    return pd.DataFrame(rows, columns=["item_id", "line", "weight"])
