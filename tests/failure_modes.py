"""Naive approaches used as regression baselines. Each is a plausible shortcut that
the tests show to fail on a concrete case."""

from __future__ import annotations

from cross_sell.train import TrainParams


def uncapped(**overrides: object) -> TrainParams:
    """Similarity without per-user, per-item, per-day caps on event counts."""
    return TrainParams(daily_caps=False, **overrides)
