"""Query orchestration: several queries over one shared, slow archive scan.

A single ``ArchiveReader`` reads the archive once.  Every query is a
subscription on that reader (see ``app.archive``).  A query added while the
sample scan is already running catches up on the records already scanned and
then shares the remaining physical reads with the first query.

Cancelling one query only removes that subscription; the reader and every
other query keep running.  Once cancellation takes effect the query's count,
matched-row count and earliest-20 detail are frozen at the values they had at
that moment: the query thread and the cancelling thread synchronise on the
run's own lock, so no record can be fed after the cancel is visible.
"""

from __future__ import annotations

import csv
import io
import threading
import time
import uuid
from typing import Dict, List, Optional

from .archive import ArchiveReader, Record, Subscription

EARLIEST_LIMIT = 20


class Query:
    """A vehicle plus optional pressure window (kPa)."""

    def __init__(self, vehicle: str, low: Optional[float], high: Optional[float]):
        self.vehicle = vehicle
        self.low = low
        self.high = high

    def out_of_bounds(self, pressure: float) -> bool:
        if self.low is not None and pressure < self.low:
            return True
        if self.high is not None and pressure > self.high:
            return True
        return False

    def describe(self) -> dict:
        return {"vehicle": self.vehicle, "low": self.low, "high": self.high}


def _parse_row(text: str) -> Optional[List[str]]:
    try:
        row = next(csv.reader(io.StringIO(text)))
    except (csv.Error, StopIteration):
        return None
    return row if len(row) >= 3 else None


class QueryRun:
    """One in-flight or finished query: its subscription and its results."""

    def __init__(self, run_id: str, query: Query, sub: Subscription, added_at: float):
        self.run_id = run_id
        self.query = query
        self.sub = sub
        self.added_at = added_at
        # Guards the result fields and the done/cancelled flags so that a
        # cancel freezes the visible results exactly where they were.
        self.lock = threading.RLock()
        self.count = 0
        self.earliest: List[dict] = []
        self.rows_seen = 0
        self.done = False
        self.cancelled = False
        self.error: Optional[str] = None
        self.finished_at: Optional[float] = None

    def feed(self, record: Record) -> bool:
        """Apply one record.  Returns False once the run is finished.

        The lock makes the check-and-feed atomic with ``cancel``: either the
        cancel happens first (feed is skipped) or this record is fully counted
        first, never a partial update visible after cancellation.
        """
        row = _parse_row(record.text)
        if row is None or row[1] != self.query.vehicle:
            return not (self.cancelled or self.done)
        try:
            pressure = float(row[2])
        except ValueError:
            return not (self.cancelled or self.done)
        with self.lock:
            if self.cancelled or self.done:
                return False
            self.rows_seen += 1
            if not self.query.out_of_bounds(pressure):
                return True
            self.count += 1
            if len(self.earliest) < EARLIEST_LIMIT:
                self.earliest.append(
                    {
                        "line": self.rows_seen,
                        "timestamp": row[0],
                        "vehicle": row[1],
                        "pressure_kpa": pressure,
                        "note": row[3] if len(row) > 3 else "",
                    }
                )
            return True

    def mark_done(self) -> None:
        with self.lock:
            if not self.cancelled:
                self.done = True

    def mark_cancelled(self) -> None:
        with self.lock:
            self.cancelled = True

    def to_dict(self) -> dict:
        with self.lock:
            return {
                "run_id": self.run_id,
                "query": self.query.describe(),
                "count": self.count,
                "earliest": list(self.earliest),
                "rows_seen": self.rows_seen,
                "done": self.done,
                "cancelled": self.cancelled,
                "error": self.error,
                "added_at": self.added_at,
                "finished_at": self.finished_at,
                "scan": self.sub.stats(),
            }


class QueryManager:
    """Owns the shared reader and the set of running query subscriptions."""

    def __init__(self, reader: ArchiveReader):
        self.reader = reader
        self._lock = threading.RLock()
        self._runs: Dict[str, QueryRun] = {}
        self._order: List[str] = []

    # -- starting a query ------------------------------------------------
    def start(self, vehicle: str, low: Optional[float], high: Optional[float]) -> QueryRun:
        query = Query(vehicle, low, high)
        sub = self.reader.subscribe()
        run = QueryRun(uuid.uuid4().hex[:12], query, sub, time.time())
        with self._lock:
            self._runs[run.run_id] = run
            self._order.append(run.run_id)
        threading.Thread(
            target=self._run_query,
            args=(run,),
            name=f"query-{run.run_id}",
            daemon=True,
        ).start()
        return run

    def _run_query(self, run: QueryRun) -> None:
        try:
            for record in run.sub:
                # feed() re-checks the flags under the run lock, so a cancel
                # arriving between iterations cannot leave a half-counted row.
                if not run.feed(record):
                    break
            else:
                run.mark_done()
        except Exception as exc:  # pragma: no cover - defensive
            with run.lock:
                run.error = f"{type(exc).__name__}: {exc}"
        finally:
            with run.lock:
                run.finished_at = time.time()
            # Subscription.close() is idempotent: it also runs from cancel(),
            # and always returns the catch-up file handle.  If a catch-up read
            # is still in flight it is awaited there and the handle is closed
            # as soon as that read returns.
            run.sub.close()

    # -- cancelling ------------------------------------------------------
    def cancel(self, run_id: str) -> Optional[QueryRun]:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            if run.done or run.cancelled:
                return run
            run.mark_cancelled()
        # Only this query's subscription is closed; the shared reader and
        # every other query keep going.  Closing unblocks the query thread
        # whether it is waiting on the broadcast queue or finishing a
        # catch-up read, and releases its own file handle.
        run.sub.close()
        return run

    def get(self, run_id: str) -> Optional[QueryRun]:
        with self._lock:
            return self._runs.get(run_id)

    def snapshot(self) -> dict:
        with self._lock:
            runs = [self._runs[rid].to_dict() for rid in self._order]
        return {"runs": runs, "archive": self.reader.stats()}
