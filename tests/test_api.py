"""End-to-end tests of the Flask API."""

from __future__ import annotations

import time

import pytest

from app import create_app
from tests.conftest import naive_query, write_archive


@pytest.fixture
def client(tmp_path):
    path = tmp_path / "archive.csv"
    rows = write_archive(path, rows=600, seed=3)
    app = create_app(
        {
            "TESTING": True,
            "ARCHIVE_PATH": str(path),
            "SLOW_DELAY_MS": 2.0,
            "QUEUE_LIMIT": 64,
        }
    )
    with app.test_client() as test_client:
        yield test_client, rows
    app.extensions["demo"].close()


def wait_for(predicate, client, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        snapshot = client.get("/api/state").get_json()
        if predicate(snapshot):
            return snapshot
        time.sleep(0.02)
    raise AssertionError("timed out waiting for API state")


def start(client, vehicle, low=None, high=None):
    response = client.post(
        "/api/queries", json={"vehicle": vehicle, "low": low, "high": high}
    )
    assert response.status_code == 201, response.get_data(as_text=True)
    return response.get_json()


def test_index_and_state(client):
    test_client, _ = client
    assert test_client.get("/").status_code == 200
    state = test_client.get("/api/state").get_json()
    assert state["ok"] is True
    assert state["runs"] == []
    assert state["archive"]["name"] == "archive.csv"


def test_validation(client):
    test_client, _ = client
    assert test_client.post("/api/queries", json={}).status_code == 400
    assert test_client.post("/api/queries", json={"vehicle": "A"}).status_code == 201
    bad = test_client.post("/api/queries", json={"vehicle": "A", "low": "abc"})
    assert bad.status_code == 400
    inverted = test_client.post(
        "/api/queries", json={"vehicle": "A", "low": 700, "high": 100}
    )
    assert inverted.status_code == 400
    assert test_client.post("/api/queries/nope/cancel").status_code == 404
    assert test_client.post("/api/delay", json={"delay_ms": -1}).status_code == 400


def test_midway_second_query_shares_read_and_both_complete(client):
    test_client, rows = client
    first = start(test_client, "A-1", 500, 700)
    time.sleep(0.15)
    second = start(test_client, "B-2", None, 550)

    snapshot = wait_for(
        lambda s: all(r["done"] for r in s["runs"]), test_client, timeout=40
    )
    archive = snapshot["archive"]
    total = len(rows)

    # Exactly one physical read of every row by the shared reader.  The
    # late query only re-reads the prefix it missed.
    assert archive["physical_rows"] == total
    runs = {r["run_id"]: r for r in snapshot["runs"]}
    late = runs[second["run_id"]]
    assert late["scan"]["catch_up_rows"] > 0
    assert late["scan"]["catch_up_rows"] <= total
    assert (
        late["scan"]["catch_up_rows"] + late["scan"]["shared_rows"]
        == total
        >= late["scan"]["shared_rows"]
    )
    assert archive["replay_rows"] == late["scan"]["catch_up_rows"]

    # Results are exact.
    assert runs[first["run_id"]]["count"] == len(naive_query(rows, "A-1", 500, 700))
    assert late["count"] == len(naive_query(rows, "B-2", None, 550))
    assert len(late["earliest"]) == min(20, late["count"])


def test_cancel_first_keeps_second_running(client):
    test_client, rows = client
    first = start(test_client, "A-1", 500, 700)
    time.sleep(0.15)
    second = start(test_client, "B-2", 500, 700)
    test_client.post(f"/api/queries/{first['run_id']}/cancel")

    snapshot = wait_for(
        lambda s: all(r["done"] or r["cancelled"] for r in s["runs"]),
        test_client,
        timeout=40,
    )
    runs = {r["run_id"]: r for r in snapshot["runs"]}
    assert runs[first["run_id"]]["cancelled"] is True
    assert runs[second["run_id"]]["cancelled"] is False
    assert runs[second["run_id"]]["done"] is True
    assert runs[second["run_id"]]["count"] == len(naive_query(rows, "B-2", 500, 700))
    # The shared reader still read every row exactly once.
    assert snapshot["archive"]["physical_rows"] == len(rows)


def test_cancel_second_keeps_first_running(client):
    test_client, rows = client
    first = start(test_client, "A-1", 500, 700)
    time.sleep(0.15)
    second = start(test_client, "B-2", 500, 700)
    test_client.post(f"/api/queries/{second['run_id']}/cancel")

    snapshot = wait_for(
        lambda s: all(r["done"] or r["cancelled"] for r in s["runs"]),
        test_client,
        timeout=40,
    )
    runs = {r["run_id"]: r for r in snapshot["runs"]}
    assert runs[second["run_id"]]["cancelled"] is True
    assert runs[first["run_id"]]["done"] is True
    assert runs[first["run_id"]]["count"] == len(naive_query(rows, "A-1", 500, 700))
    assert snapshot["archive"]["physical_rows"] == len(rows)


def test_cancel_and_restart_query_does_not_disturb_others(client):
    test_client, rows = client
    first = start(test_client, "A-1", 500, 700)
    time.sleep(0.1)
    second = start(test_client, "B-2", 500, 700)
    time.sleep(0.05)
    test_client.post(f"/api/queries/{second['run_id']}/cancel")
    third = start(test_client, "C-1", 500, 700)

    snapshot = wait_for(
        lambda s: all(r["done"] or r["cancelled"] for r in s["runs"]),
        test_client,
        timeout=40,
    )
    runs = {r["run_id"]: r for r in snapshot["runs"]}
    assert runs[first["run_id"]]["done"] is True
    assert runs[second["run_id"]]["cancelled"] is True
    assert runs[third["run_id"]]["done"] is True
    assert runs[third["run_id"]]["count"] == len(naive_query(rows, "C-1", 500, 700))


def test_reset_clears_everything(client):
    test_client, _ = client
    start(test_client, "A-1", 500, 700)
    time.sleep(0.05)
    response = test_client.post("/api/reset")
    assert response.status_code == 200
    assert response.get_json()["runs"] == []
    state = test_client.get("/api/state").get_json()
    assert state["archive"]["physical_rows"] == 0
    assert state["archive"]["replay_rows"] == 0


def test_catch_up_delay_endpoint_and_validation(client):
    test_client, _ = client
    bad = test_client.post(
        "/api/catch-up-delay", json={"delay_ms": "nope"}
    )
    assert bad.status_code == 400
    negative = test_client.post(
        "/api/catch-up-delay", json={"delay_ms": -5}
    )
    assert negative.status_code == 400

    ok = test_client.post("/api/catch-up-delay", json={"delay_ms": 150})
    assert ok.status_code == 200
    assert ok.get_json()["catch_up_delay_ms"] == 150.0

    state = test_client.get("/api/state").get_json()
    assert state["catch_up_delay_ms"] == 150.0
    # The independent catch-up slowdown must not touch the scan delay.
    assert state["delay_ms"] == 2.0
    assert state["archive"]["catch_up_delay_seconds"] == 0.15

    # Reset keeps the configured slowdowns but restarts the scan at row zero.
    test_client.post("/api/delay", json={"delay_ms": 12})
    test_client.post("/api/catch-up-delay", json={"delay_ms": 80})
    reset = test_client.post("/api/reset").get_json()
    assert reset["delay_ms"] == 12.0
    assert reset["catch_up_delay_ms"] == 80.0
    assert reset["archive"]["physical_rows"] == 0


def test_cancel_during_slow_catch_up_keeps_frozen_results(client):
    test_client, rows = client
    # Only slow the catch-up reads; the shared scan stays quick.
    test_client.post("/api/catch-up-delay", json={"delay_ms": 120})
    first = start(test_client, "A-1", 500, 700)
    time.sleep(0.15)
    late = start(test_client, "B-2", 500, 700)
    # The late query is now replaying its prefix with slow catch-up reads.
    time.sleep(0.2)
    cancel = test_client.post(
        f"/api/queries/{late['run_id']}/cancel"
    ).get_json()
    assert cancel["cancelled"] is True
    frozen_count = cancel["count"]
    frozen_earliest = cancel["earliest"]

    time.sleep(0.4)
    state = test_client.get("/api/state").get_json()
    run = next(r for r in state["runs"] if r["run_id"] == late["run_id"])
    assert run["cancelled"] is True
    assert run["count"] == frozen_count
    assert run["earliest"] == frozen_earliest

    # The first query is unaffected and still completes with exact results.
    snapshot = wait_for(
        lambda s: all(r["done"] or r["cancelled"] for r in s["runs"]),
        test_client,
        timeout=40,
    )
    runs = {r["run_id"]: r for r in snapshot["runs"]}
    assert runs[first["run_id"]]["done"] is True
    assert runs[first["run_id"]]["count"] == len(
        naive_query(rows, "A-1", 500, 700)
    )
