import pytest

from cross_sell import db
from cross_sell.config import WorldConfig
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
