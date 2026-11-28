"""A collection written in one burst still gets a full sample.

Documents inserted in a burst -- a bulk load, a data migration -- share a few
seconds and one process's random bytes, so their ObjectIds sit in a handful
of tight clusters.  Seeking to random ``_id`` values then slides to the start
of the same cluster every time: an 81,000-document collection was sampled as
25 documents, and nothing in it could be classified or linked.

Needs a local MongoDB you may write to (``PIISCANNER_TEST_MONGO_DSN``);
skips without one.  Never point it at a database holding real data.
"""

from __future__ import annotations

import os

import pytest

DSN = os.environ.get("PIISCANNER_TEST_MONGO_DSN",
                     "mongodb://127.0.0.1:27017/?directConnection=true")
DB = "piiscanner_burst_sampling_test"
DOCUMENTS = 30_000


@pytest.fixture(scope="module")
def connector():
    pymongo = pytest.importorskip("pymongo")
    client = pymongo.MongoClient(DSN, serverSelectionTimeoutMS=2000)
    try:
        client.admin.command("ping")
    except Exception:  # noqa: BLE001
        pytest.skip("needs a local MongoDB")
    client.drop_database(DB)
    client[DB]["events"].insert_many(
        [{"n": i, "user": f"user-{i % 500}"} for i in range(DOCUMENTS)])
    from piiscanner.config import ScanConfig, build_connector

    base, _, query = DSN.partition("?")
    source = f"{base.rstrip('/')}/{DB}" + (f"?{query}" if query else "")
    conn = build_connector(ScanConfig(source=source))
    with conn:
        yield conn
    client.drop_database(DB)
    client.close()


def test_a_burst_written_collection_is_fully_sampled(connector) -> None:
    sample = connector._sample_documents(DB, "events", 2_000)
    assert len(sample) >= 1_800, len(sample)


def test_the_sample_is_spread_not_one_run(connector) -> None:
    sample = connector._sample_documents(DB, "events", 2_000)
    numbers = sorted(v for doc in sample for v in doc.get("n", []))
    # A run read from one place would be ~2,000 consecutive numbers.
    assert numbers[-1] - numbers[0] > DOCUMENTS * 0.8
    assert len({v for doc in sample for v in doc.get("user", [])}) > 400
