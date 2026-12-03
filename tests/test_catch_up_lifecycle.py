"""Regression tests for catch-up reads, cancellation and handle cleanup.

These cover the failure modes where a slow catch-up disk read used to block
the shared scan and to make cancellation wait for the read; where a query's
catch-up file handle could stay open; and where cancellation had to leave the
count and the earliest-20 detail frozen.
"""

from __future__ import annotations

import glob
import os
import threading
import time

from app.archive import ArchiveReader
from app.query import QueryManager
from tests.conftest import naive_query, write_archive


def wait_until(predicate, timeout=20.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    raise AssertionError("condition not met before timeout")


def archive_fds(path: str) -> set:
    target = os.path.abspath(path)
    out = set()
    for fd in glob.glob("/proc/self/fd/*"):
        try:
            link = os.readlink(fd)
        except OSError:
            continue
        if target in link:
            out.add(link)
    return out


def test_cancel_returns_while_catch_up_read_in_flight(tmp_path):
    path = tmp_path / "archive.csv"
    rows = write_archive(path, rows=120, seed=31)
    # 200 ms per catch-up row: a read is clearly in flight when we cancel.
    reader = ArchiveReader(str(path), delay=0.0, catch_up_delay=0.2)
    try:
        first = reader.subscribe()
        list(first)
        assert reader.stats()["eof"]

        late = reader.subscribe()
        handle = late._replay_fp
        worker = threading.Thread(target=lambda: list(late), daemon=True)
        worker.start()
        time.sleep(0.3)  # the first slow catch-up read is running

        start = time.time()
        late.close()
        elapsed = time.time() - start
        worker.join(timeout=5)

        # Cancellation takes effect before the (slow) read returns.
        assert elapsed < 0.25
        # The in-flight read is awaited and the handle is then returned.
        assert handle.closed
        assert late._replay_fp is None
    finally:
        reader.close()


def test_cancel_freezes_count_and_detail(tmp_path):
    path = tmp_path / "archive.csv"
    rows = write_archive(path, rows=400, seed=32)
    reader = ArchiveReader(str(path), queue_limit=8, delay=0.002, catch_up_delay=0.05)
    manager = QueryManager(reader)
    try:
        primary = manager.start("A-1", 480.0, 720.0)
        time.sleep(0.1)
        late = manager.start("B-2", 480.0, 720.0)
        time.sleep(0.3)

        manager.cancel(late.run_id)
        count, seen = late.count, late.rows_seen
        earliest = [dict(item) for item in late.earliest]
        assert late.cancelled
        # Give any (incorrect) post-cancel feeding a chance to happen.
        time.sleep(0.5)
        assert late.count == count
        assert late.rows_seen == seen
        assert late.earliest == earliest

        wait_until(lambda: primary.done)
        assert primary.count == len(naive_query(rows, "A-1", 480.0, 720.0))
    finally:
        reader.close()


def test_handles_returned_after_finish_cancel_and_reader_close(tmp_path):
    path = tmp_path / "archive.csv"
    write_archive(path, rows=150, seed=33)
    # Slow catch-up keeps the late queries' handles open for a while, so the
    # cancel path and the normal-finish path are both exercised.
    reader = ArchiveReader(str(path), queue_limit=16, delay=0.002,
                           catch_up_delay=0.03)
    manager = QueryManager(reader)
    try:
        runs = [manager.start("A-1", 480.0, 720.0)]
        time.sleep(0.05)
        runs.append(manager.start("B-2", 480.0, 720.0))
        runs.append(manager.start("C-1", 480.0, 720.0))

        # While at least one catch-up handle is open, cancel a late query:
        # its in-flight read is awaited and its handle is returned promptly.
        time.sleep(0.1)
        manager.cancel(runs[1].run_id)
        assert runs[1].sub._replay_fp is None

        wait_until(lambda: all(r.done or r.cancelled for r in runs))
        # After normal completion every remaining subscription has released
        # its own handle as well.
        wait_until(lambda: all(r.sub._replay_fp is None for r in runs))
    finally:
        reader.close()
    # Nothing keeps an open descriptor on the archive afterwards.
    assert archive_fds(str(path)) == set()


def test_slow_catch_up_never_stalls_shared_scan(tmp_path):
    path = tmp_path / "archive.csv"
    rows = write_archive(path, rows=200, seed=34)
    # Catch-up is deliberately much slower than the shared scan.
    reader = ArchiveReader(str(path), queue_limit=64, delay=0.005, catch_up_delay=0.05)
    try:
        primary = reader.subscribe()
        primary_worker = threading.Thread(target=lambda: list(primary), daemon=True)
        primary_worker.start()
        time.sleep(0.12)
        assert not reader.stats()["eof"]

        late = reader.subscribe()
        late_worker = threading.Thread(target=lambda: list(late), daemon=True)
        late_worker.start()

        # Replaying the whole prefix alone would take ~rows * 50ms; the
        # shared scan must reach EOF on its own, much sooner.
        wait_until(lambda: reader.stats()["eof"], timeout=10.0)
        primary_worker.join(timeout=10)
        late_worker.join(timeout=20)
        assert late.catch_up_rows + late.shared_rows == len(rows)
        assert reader.stats()["physical_rows"] == len(rows)
    finally:
        reader.close()


def test_backlog_bounded_queue_keeps_exact_ordered_results(tmp_path):
    path = tmp_path / "archive.csv"
    rows = write_archive(path, rows=500, seed=35)
    reader = ArchiveReader(str(path), queue_limit=4, delay=0.001, catch_up_delay=0.02)
    manager = QueryManager(reader)
    try:
        a = manager.start("A-1", 480.0, 720.0)
        time.sleep(0.1)
        b = manager.start("B-2", 480.0, 720.0)
        c = manager.start("C-1", None, 550.0)
        wait_until(lambda: a.done and b.done and c.done, timeout=40.0)

        # The backlog forced catch-up target moves instead of stalling.
        assert reader.stats()["rebases"] > 0
        # Every surviving query still processed each row exactly once and in
        # archive order; counts and the earliest-20 detail stay exact.
        for run, vehicle, low, high in (
            (a, "A-1", 480.0, 720.0),
            (b, "B-2", 480.0, 720.0),
            (c, "C-1", None, 550.0),
        ):
            expected = naive_query(rows, vehicle, low, high)
            assert run.count == len(expected)
            assert [item["timestamp"] for item in run.earliest] == [
                item[0] for item in expected[:20]
            ]
            assert (
                run.sub.catch_up_rows + run.sub.shared_rows == len(rows)
            )
    finally:
        reader.close()


def test_catch_up_delay_is_independent_of_scan_delay(tmp_path):
    path = tmp_path / "archive.csv"
    write_archive(path, rows=40, seed=36)
    reader = ArchiveReader(str(path), delay=0.001, catch_up_delay=0.0)
    try:
        reader.set_catch_up_delay(0.075)
        assert abs(reader.catch_up_delay - 0.075) < 1e-9
        # The shared scan delay is unchanged by the catch-up setting.
        assert abs(reader.delay - 0.001) < 1e-9
        reader.set_delay(0.004)
        assert abs(reader.catch_up_delay - 0.075) < 1e-9
        # Values are clamped to their supported ranges.
        assert reader.set_catch_up_delay(-1) == 0.0
        assert reader.set_catch_up_delay(999) == 30.0
    finally:
        reader.close()


def test_cancel_racing_feed_always_freezes_consistent_totals(tmp_path):
    """Hammer cancel against row processing; the frozen totals must be
    internally consistent (count never exceeds matched rows, earliest never
    exceeds 20) and must never change after the cancel is observed."""
    path = tmp_path / "archive.csv"
    write_archive(path, rows=600, seed=37)
    reader = ArchiveReader(str(path), queue_limit=8, delay=0.0005,
                           catch_up_delay=0.002)
    manager = QueryManager(reader)
    try:
        vehicles = ["A-1", "A-2", "B-1", "B-2", "C-1"]
        for round_no in range(8):
            run = manager.start(vehicles[round_no % len(vehicles)], 480.0, 720.0)
            # Cancel at a random-ish point during the run.
            time.sleep(0.005 + (round_no % 5) * 0.004)
            manager.cancel(run.run_id)
            wait_until(
                lambda r=run: r.cancelled and r.finished_at is not None,
                timeout=15.0,
            )
            count, seen = run.count, run.rows_seen
            earliest = [dict(item) for item in run.earliest]
            assert 0 <= count <= seen
            assert len(earliest) <= 20
            assert len(earliest) == min(20, count)
            # No further mutation once cancellation has taken effect.
            time.sleep(0.05)
            assert run.count == count
            assert run.rows_seen == seen
            assert run.earliest == earliest
    finally:
        reader.close()
