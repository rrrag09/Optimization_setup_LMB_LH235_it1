"""
poller.py
=========

Background thread (or synchronous helper) that scans remote ``Sim_files``
directories for completed result JSON files written by ``worker_sim.py``.

Lifecycle
---------
* ``start()`` launches the background thread
* ``stop()``  signals the thread to exit and joins it
* ``poll_once()`` does a single scan cycle synchronously (used in tests)
* Each poll cycle walks every worker dir, parses every
  ``trial_*_result.json``, pushes a tuple onto a thread-safe queue, then
  deletes the file.

Queue contract
--------------
Each item pushed is a ``dict`` with keys:
  - ``trial_id``   : int
  - ``status``     : str   (worker's status: ``"ok"`` or failure kind)
  - ``raw_metrics``: dict  (empty on failure)
  - ``error``      : str | None
  - ``worker_path``: str   (which worker produced this result)

Dead-worker detection
---------------------
If a worker dir cannot be listed for longer than
``stale_worker_seconds`` (default 30 min), the worker is marked
``DEAD`` so the dispatcher stops sending it new trials.  If it becomes
listable again, it's marked ``IDLE`` on the next successful poll.
"""
import json
import logging
import os
import queue
import threading
import time
from typing import Optional

from .dispatcher import WorkerPool, STATUS_DEAD

logger = logging.getLogger(__name__)


class ResultPoller:
    """
    Scans remote worker dirs for ``trial_*_result.json`` files.

    Parameters
    ----------
    pool : WorkerPool
        The dispatcher pool whose workers we should scan.
    result_queue : queue.Queue
        Thread-safe queue that receives one dict per completed trial.
    poll_interval_seconds : float
        How long the background thread sleeps between scan cycles.
    stale_worker_seconds : float
        A worker that fails ``os.listdir`` for this long is marked DEAD.
    """

    def __init__(
        self,
        pool: WorkerPool,
        result_queue: "queue.Queue",
        poll_interval_seconds: float = 600.0,
        stale_worker_seconds: float = 1800.0,
    ):
        self.pool = pool
        self.queue = result_queue
        self.poll_interval_seconds = max(0.5, float(poll_interval_seconds))
        self.stale_worker_seconds = float(stale_worker_seconds)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cycles_completed = 0
        self._results_collected = 0

    # ------------------------------------------------------------------
    # Background thread lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="CasparResultPoller",
            daemon=True,
        )
        self._thread.start()
        logger.info("[Poller] Started (interval=%.1fs, stale_after=%.1fs)",
                    self.poll_interval_seconds, self.stale_worker_seconds)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        logger.info("[Poller] Stopped (cycles=%d, results=%d)",
                    self._cycles_completed, self._results_collected)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Scan logic (synchronous + thread entry point)
    # ------------------------------------------------------------------
    def poll_once(self) -> int:
        """
        Walk every worker dir, parse every ``trial_*_result.json``,
        push to the queue, delete the file.  Returns the number of
        results collected in this cycle.
        """
        collected = 0
        now = time.time()
        for worker in list(self.pool.workers):  # snapshot -- pool may mutate
            worker_path = worker.path
            try:
                entries = os.listdir(worker_path)
            except OSError as e:
                # Track liveness; mark DEAD if it's been too long.
                age = now - worker.last_seen_ok_at
                if age > self.stale_worker_seconds and worker.status != STATUS_DEAD:
                    logger.warning(
                        "[Poller] Worker %s unreachable for %.0fs; marking DEAD: %s",
                        worker_path, age, e,
                    )
                    self.pool.mark_worker_dead(worker_path, str(e))
                continue

            # Worker is reachable -- refresh its liveness timestamp.
            self.pool.mark_worker_alive(worker_path)

            for fname in entries:
                if not (fname.startswith("trial_") and fname.endswith("_result.json")):
                    continue
                # Skip tmp files from worker_sim's atomic write
                if fname.endswith(".tmp"):
                    continue
                result_path = os.path.join(worker_path, fname)
                trial_id = self._parse_trial_id_from_filename(fname)
                if trial_id is None:
                    continue
                payload = self._safe_read_json(result_path)
                if payload is None:
                    # Corrupt or partial; skip this cycle, retry next.
                    continue
                # Push to queue, then delete file.
                payload["worker_path"] = worker_path
                self.queue.put(payload)
                try:
                    os.remove(result_path)
                except OSError as e:
                    logger.warning("[Poller] Could not delete %s: %s", result_path, e)
                # Notify the pool so the worker goes IDLE.
                status = payload.get("status", "unknown")
                self.pool.mark_result_arrived(trial_id, status)
                collected += 1

        if collected > 0:
            logger.info("[Poller] Cycle collected %d result(s)", collected)
        return collected

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        # First cycle runs immediately so the user sees feedback quickly.
        while not self._stop_event.is_set():
            try:
                n = self.poll_once()
                self._cycles_completed += 1
                self._results_collected += n
            except Exception as e:
                logger.exception("[Poller] Unhandled error in poll cycle: %s", e)
            # Sleep in small chunks so stop() is responsive.
            slept = 0.0
            step = min(1.0, self.poll_interval_seconds)
            while slept < self.poll_interval_seconds and not self._stop_event.is_set():
                time.sleep(step)
                slept += step

    @staticmethod
    def _parse_trial_id_from_filename(fname: str) -> Optional[int]:
        # Expected: trial_<id>_result.json
        parts = fname[:-len("_result.json")].split("_")
        if len(parts) != 2 or parts[0] != "trial":
            return None
        try:
            return int(parts[1])
        except ValueError:
            return None

    @staticmethod
    def _safe_read_json(path: str) -> Optional[dict]:
        try:
            with open(path, "r") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("[Poller] Could not read %s: %s", path, e)
            return None