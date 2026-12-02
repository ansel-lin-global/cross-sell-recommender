import pytest

from cross_sell import db, did, online
from cross_sell.config import SCENARIOS, WorldConfig
from cross_sell.world import build_world

SMALL = WorldConfig(n_users=6_000)


@pytest.fixture(scope="session")
def world():
    return build_world(SMALL)


@pytest.fixture(scope="session")
def con(world):
    connection = db.connect()
    db.load_world(connection, world)
    return connection


@pytest.fixture(scope="session")
def full():
    """Full-size world: the online estimates are only meaningful at realistic volume."""
    world = build_world(WorldConfig())
    con = db.connect()
    db.load_world(con, world)
    slots = online.live_slots(con, world)
    panels = {name: online.send_panel(world, slots, e) for name, e in SCENARIOS.items()}
    truths = {name: did.true_ratio(world, slots, e) for name, e in SCENARIOS.items()}
    return world, slots, panels, truths
