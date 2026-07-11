"""
dispatcher.py
=============

WorkerPool that lives in the CWD optimizer process.  Manages a set of
remote ``Sim_files`` directories (each a "worker"), picks an IDLE worker
when the optimizer asks for a new trial, and spawns ``worker_sim.py`` on
that worker as a detached subprocess.

Thread-safety
-------------
This class is called ONLY from the main thread of the optimizer.  The
poller thread writes back to the pool via a single public method
(``mark_result_arrived``) which uses a ``threading.Lock`` to guard the
shared ``workers`` list.  All other methods are main-thread only.

Public API
----------
* ``WorkerPool(worker_paths, python_executable, worker_script_name)``
* ``pool.dispatch(trial_id, parameters, constraints) -> DispatchHandle | None``
* ``pool.mark_result_arrived(trial_id, status)``
* ``pool.mark_timeout(trial_id)``
* ``pool.mark_worker_dead(worker_path, reason)``
* ``pool.get_status_json() -> dict``     (debug snapshot)
"""
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Status constants
STATUS_IDLE = "IDLE"
STATUS_BUSY = "BUSY"
STATUS_DEAD = "DEAD"

# Windows-specific flags for detaching the child from the parent's console.
# On non-Windows they're silently ignored by Popen.
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200


@dataclass
class Worker:
    """One remote Sim_files directory."""
    path: str
    capacity: int = 1
    status: str = STATUS_IDLE
    active_trials: set = field(default_factory=set)
    last_seen_ok_at: float = 0.0
    completed_count: int = 0
    failed_count: int = 0
    last_error: Optional[str] = None

    @property
    def is_idle(self) -> bool:
        return self.status != STATUS_DEAD and len(self.active_trials) < self.capacity

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "status": self.status,
            "active_trials": list(self.active_trials),
            "last_seen_ok_at": self.last_seen_ok_at,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "last_error": self.last_error,
        }


@dataclass
class DispatchHandle:
    """Returned by ``WorkerPool.dispatch`` so the caller can correlate."""
    trial_id: int
    worker_path: str
    pid: Optional[int]
    dispatched_at: float
    parameters: dict
    constraints: dict


class WorkerPool:
    """
    Pool of remote Sim_files directories.  Picks IDLE workers round-robin.

    A worker is "DEAD" if its directory cannot be listed for longer than
    ``stale_worker_seconds`` (set by the poller).  Dispatch skips DEAD
    workers; an existing in-flight trial on a DEAD worker is killed by
    the main loop on the next timeout check.
    """

    def __init__(
        self,
        worker_paths: List[str],
        python_executable: Optional[str] = None,
        worker_script_name: str = "worker_sim.py",
        stale_worker_seconds: float = 1800.0,
        worker_timeout_seconds: float = 172800.0,
        use_remote_daemons: bool = False,
        capacity_per_worker: int = 1,
    ):
        self._lock = threading.Lock()
        self.python_executable = python_executable or sys.executable
        self.worker_script_name = worker_script_name
        self.stale_worker_seconds = stale_worker_seconds
        self.worker_timeout_seconds = worker_timeout_seconds
        self.use_remote_daemons = use_remote_daemons
        self.capacity_per_worker = capacity_per_worker

        self.workers: List[Worker] = []
        self._rr_index: int = 0  # round-robin cursor (guarded by lock when reading)
        self._pending: Dict[int, DispatchHandle] = {}

        now = time.time()
        for path in worker_paths:
            path = os.path.abspath(path)
            w = Worker(path=path, capacity=self.capacity_per_worker, last_seen_ok_at=now)
            # Initial liveness check
            if not os.path.isdir(path):
                w.status = STATUS_DEAD
                w.last_error = f"Path not a directory at startup: {path}"
                logger.warning("[WorkerPool] Worker path missing at startup: %s", path)
            else:
                logger.info("[WorkerPool] Worker registered: %s", path)
            self.workers.append(w)

    # ------------------------------------------------------------------
    # Read-only inspection (safe from any thread)
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.workers)

    def idle_count(self) -> int:
        with self._lock:
            return sum(w.capacity - len(w.active_trials) for w in self.workers if w.status != STATUS_DEAD)

    def busy_count(self) -> int:
        with self._lock:
            return sum(len(w.active_trials) for w in self.workers if w.status != STATUS_DEAD)

    def get_status_json(self) -> dict:
        """Snapshot of the pool for logging / external monitoring."""
        with self._lock:
            return {
                "python_executable": self.python_executable,
                "worker_script": self.worker_script_name,
                "workers": [w.to_dict() for w in self.workers],
                "pending_trial_count": len(self._pending),
            }

    # ------------------------------------------------------------------
    # Main-thread API
    # ------------------------------------------------------------------
    def dispatch(
        self,
        trial_id: int,
        parameters: dict,
        constraints: Optional[dict] = None,
        timeout_seconds: Optional[float] = None,
        simulate: bool = False,
    ) -> Optional[DispatchHandle]:
        """
        Pick an IDLE worker, write the request JSON, spawn ``worker_sim.py``
        as a detached subprocess.  Returns the ``DispatchHandle`` so the
        main loop can track pending trials; returns ``None`` if no worker
        is currently free.

        ``simulate=True`` skips the subprocess spawn — used by tests to
        exercise dispatcher+poller state transitions without needing a
        working ``fsti_piston.exe`` on the worker.
        """
        timeout_seconds = timeout_seconds or self.worker_timeout_seconds
        worker = self._pick_idle_worker()
        if worker is None:
            logger.debug("[WorkerPool] No IDLE worker for trial %d", trial_id)
            return None

        # 1. Write request JSON
        request_path = os.path.join(worker.path, f"trial_{trial_id}_request.json")
        try:
            payload = {
                "trial_id": trial_id,
                "parameters": parameters,
                "constraints": constraints or {},
                "profile_filename": f"profile_{trial_id}.txt",
                "timeout_seconds": timeout_seconds,
            }
            tmp = request_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp, request_path)
        except Exception as e:
            logger.error("[WorkerPool] Failed to write request for trial %d: %s",
                         trial_id, e)
            worker.last_error = str(e)
            worker.status = STATUS_IDLE
            return None

        # 2. Spawn worker subprocess (skipped in simulate mode for tests)
        cmd = [self.python_executable, self.worker_script_name, str(trial_id)]
        kwargs = {
            "cwd": worker.path,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin":  subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
            kwargs["close_fds"] = True

        if simulate or self.use_remote_daemons:
            # Test-only path or daemon mode: skip Popen but mark worker BUSY
            pid = -1
        else:
            try:
                proc = subprocess.Popen(cmd, **kwargs)
                pid = proc.pid
            except Exception as e:
                logger.error("[WorkerPool] Failed to spawn worker for trial %d: %s",
                             trial_id, e)
                try:
                    os.remove(request_path)
                except OSError:
                    pass
                worker.last_error = str(e)
                worker.status = STATUS_IDLE
                return None

        # 3. Mark worker BUSY + record handle
        with self._lock:
            worker.active_trials.add(trial_id)
            if not worker.is_idle:
                worker.status = STATUS_BUSY
            worker.last_error = None
            handle = DispatchHandle(
                trial_id=trial_id,
                worker_path=worker.path,
                pid=pid,
                dispatched_at=time.time(),
                parameters=parameters,
                constraints=constraints or {},
            )
            self._pending[trial_id] = handle

        logger.info("[WorkerPool] Dispatched trial %d -> %s (pid=%s, idle_remaining=%d)",
                    trial_id, worker.path, pid, self.idle_count())
        return handle

    def get_pending(self) -> List[DispatchHandle]:
        """Snapshot of currently in-flight trials (for timeout enforcement)."""
        with self._lock:
            return list(self._pending.values())

    def get_handle(self, trial_id: int) -> Optional[DispatchHandle]:
        with self._lock:
            return self._pending.get(trial_id)

    # ------------------------------------------------------------------
    # Poller-thread API (guarded by lock)
    # ------------------------------------------------------------------
    def mark_result_arrived(self, trial_id: int, status: str) -> None:
        """
        Called by the poller when it picks up ``trial_<id>_result.json``
        for this trial.  Marks the worker IDLE and increments counters.

        ``status`` is the worker's status string: ``"ok"``, ``"simulation_failed"``,
        ``"worker_exception"``, ``"request_corrupt"``, etc.
        """
        with self._lock:
            handle = self._pending.pop(trial_id, None)
            if handle is None:
                # Already cleared by timeout — nothing to do.
                return
            worker = self._find_worker_by_path(handle.worker_path)
            if worker is None:
                return
            worker.active_trials.discard(trial_id)
            if worker.is_idle and worker.status != STATUS_DEAD:
                worker.status = STATUS_IDLE
            if status == "ok":
                worker.completed_count += 1
            else:
                worker.failed_count += 1
                worker.last_error = f"trial {trial_id} status={status}"

    def mark_timeout(self, trial_id: int) -> Optional[DispatchHandle]:
        """
        Called by the main loop when a trial has been in-flight longer than
        ``worker_timeout_seconds``.  Kills the subprocess if possible,
        marks the worker IDLE, and returns the handle so the caller can
        tell the optimizer.
        """
        with self._lock:
            handle = self._pending.pop(trial_id, None)
            if handle is None:
                return None
            worker = self._find_worker_by_path(handle.worker_path)
            if worker is None:
                return handle

            pid = handle.pid
            worker.active_trials.discard(trial_id)
            if worker.is_idle and worker.status != STATUS_DEAD:
                worker.status = STATUS_IDLE
            worker.failed_count += 1
            worker.last_error = f"trial {trial_id} timed out"

        # Best-effort kill OUTSIDE the lock so we don't block other workers.
        if pid is not None and os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True, timeout=10,
                )
            except Exception as e:
                logger.warning("[WorkerPool] taskkill failed for pid %s: %s", pid, e)
        return handle

    def mark_worker_dead(self, worker_path: str, reason: str) -> None:
        """Mark a worker DEAD (its directory can no longer be listed)."""
        with self._lock:
            worker = self._find_worker_by_path(worker_path)
            if worker is None:
                return
            worker.status = STATUS_DEAD
            worker.last_error = reason

    def mark_worker_alive(self, worker_path: str) -> None:
        """Mark a previously-DEAD worker back to IDLE (if its dir is now readable)."""
        with self._lock:
            worker = self._find_worker_by_path(worker_path)
            if worker is None:
                return
            if worker.status == STATUS_DEAD and os.path.isdir(worker.path):
                worker.status = STATUS_IDLE
                worker.last_error = None
                worker.last_seen_ok_at = time.time()
                logger.info("[WorkerPool] Worker recovered: %s", worker.path)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _pick_idle_worker(self) -> Optional[Worker]:
        """
        Round-robin scan for an IDLE worker.  Does NOT hold the lock because
        it only reads status; main-thread-only call.
        """
        if not self.workers:
            return None
        n = len(self.workers)
        for offset in range(n):
            idx = (self._rr_index + offset) % n
            w = self.workers[idx]
            if w.is_idle:
                self._rr_index = (idx + 1) % n
                return w
        return None

    def _find_worker_by_path(self, path: str) -> Optional[Worker]:
        for w in self.workers:
            if os.path.normcase(w.path) == os.path.normcase(path):
                return w
        return None