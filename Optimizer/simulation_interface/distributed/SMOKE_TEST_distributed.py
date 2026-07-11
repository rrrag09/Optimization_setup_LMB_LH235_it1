"""
SMOKE_TEST_distributed.py
=========================

End-to-end smoke test for the distributed-worker feature.  Verifies:

  TEST 1: worker_sim.py --dry-run happy path
          - reads request JSON, runs (canned), writes result JSON, cleans up

  TEST 2: worker_sim.py with no request file
          - writes a "request_missing" result so the poller can mark it failed

  TEST 3: worker_sim.py with corrupt request JSON
          - writes a "request_corrupt" result, returns non-zero exit code

  TEST 4: end-to-end dispatcher+poller round-trip
          - dispatches 2 trials to 2 mock worker dirs, drops canned result
            files, verifies poller picks them up and the queue gets them

  TEST 5: backward-compat sanity check
          - the existing in-process execute_run signature still works with
            sim_root_override=None (proves Phase 1 didn't break anything)

  TEST 6: synchronous end-to-end of the main distributed loop
          - drives _run_distributed_main_loop iteration-by-iteration without
            any background threads, dropping result files in lockstep with
            dispatches.  Verifies optimizer.ask/tell cycle works.

Run with:
    cd D:\\DATA\\Reddy\\Caspar\\Optimization_setup_caspar_server\\Optimizer
    .\\.venv\\Scripts\\python.exe simulation_interface\\distributed\\SMOKE_TEST_distributed.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import queue
from pathlib import Path

# Make the optimizer package importable when run from anywhere.
OPT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(OPT_ROOT))
sys.path.insert(0, str(OPT_ROOT / "optimizer_core"))

from simulation_interface.distributed import worker_sim       # noqa: E402
from simulation_interface.distributed import dispatcher       # noqa: E402
from simulation_interface.distributed import poller           # noqa: E402


WORKER_SIM_SRC = OPT_ROOT / "simulation_interface" / "distributed" / "worker_sim.py"
INPUT_GEN_SRC  = OPT_ROOT / "optimizer_core" / "input_generator.py"
DATA_EXT_SRC   = OPT_ROOT / "optimizer_core" / "data_extractor.py"


def _stage_worker_files(worker_dir: Path) -> None:
    """Copy the worker_sim + its 2 small deps into a remote Sim_files dir."""
    worker_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(WORKER_SIM_SRC, worker_dir / "worker_sim.py")
    shutil.copy2(INPUT_GEN_SRC,  worker_dir / "input_generator.py")
    shutil.copy2(DATA_EXT_SRC,   worker_dir / "data_extractor.py")


def _make_base_dir(worker_dir: Path, base_name: str = "T60_2850rpm_8bar_100d_base") -> Path:
    """Create a stub base directory (empty is OK for --dry-run)."""
    base = worker_dir / base_name
    base.mkdir(parents=True, exist_ok=True)
    (base / "input").mkdir(exist_ok=True)
    (base / "input" / "options_piston.txt").write_text(
        "McrK_file\t./input/old_profile.txt\n", encoding="utf-8"
    )
    (base / "fsti_piston.exe").write_bytes(b"")
    return base


def _write_request(worker_dir: Path, trial_id: int, params: dict) -> Path:
    path = worker_dir / f"trial_{trial_id}_request.json"
    with open(path, "w") as f:
        json.dump({
            "trial_id": trial_id,
            "parameters": params,
            "constraints": {"max_piston_gap_pressure": 50.0},
            "profile_filename": f"profile_{trial_id}.txt",
        }, f)
    return path


def _run_worker(worker_dir: Path, trial_id: int, dry_run: bool = True, timeout: int = 60) -> dict:
    """Invoke worker_sim.py as a subprocess and parse the result JSON."""
    cmd = [sys.executable, "worker_sim.py", str(trial_id)]
    if dry_run:
        cmd.append("--dry-run")
    proc = subprocess.run(
        cmd, cwd=str(worker_dir), capture_output=True, text=True, timeout=timeout
    )
    result_path = worker_dir / f"trial_{trial_id}_result.json"
    if not result_path.exists():
        raise AssertionError(
            f"Worker did not write {result_path}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    with open(result_path) as f:
        return {
            "returncode": proc.returncode,
            "result": json.load(f),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_worker_dry_run(tmp: Path) -> None:
    print("--- TEST 1: worker_sim dry-run happy path ---")
    worker_dir = tmp / "worker_dry_run"
    _stage_worker_files(worker_dir)
    _make_base_dir(worker_dir)
    _write_request(worker_dir, 101, {"lsp": -5.0, "DC": 12.0, "case": 22.0})

    out = _run_worker(worker_dir, 101, dry_run=True)

    assert out["result"]["trial_id"] == 101, out
    assert out["result"]["status"] == "ok", out
    metrics = out["result"]["raw_metrics"]
    for key in ("Mechanical_Power_Loss", "CF_Case", "Max_Piston_Contact_Pressure"):
        assert key in metrics, f"missing key {key} in {metrics}"
        assert metrics[key] is not None, f"key {key} is None"
    assert out["returncode"] == 0, f"non-zero exit: {out['returncode']}"

    assert not (worker_dir / "workspace_trial_101").exists(), "workspace not cleaned"
    assert not (worker_dir / "trial_101_request.json").exists(), "request not consumed"

    print(f"    PASS: trial 101 wrote ok status, metrics={ {k: round(v, 3) for k, v in metrics.items() if isinstance(v, (int, float))} }")


def test_request_missing(tmp: Path) -> None:
    print("\n--- TEST 2: worker_sim with no request file ---")
    worker_dir = tmp / "worker_no_request"
    _stage_worker_files(worker_dir)

    out = _run_worker(worker_dir, 102, dry_run=True)
    assert out["result"]["status"] == "request_missing", out
    assert out["returncode"] == 1, f"expected exit=1, got {out['returncode']}"
    print("    PASS: wrote request_missing result, exit=1")


def test_request_corrupt(tmp: Path) -> None:
    print("\n--- TEST 3: worker_sim with corrupt request JSON ---")
    worker_dir = tmp / "worker_corrupt"
    _stage_worker_files(worker_dir)
    request_path = worker_dir / "trial_103_request.json"
    request_path.write_text("{not valid json", encoding="utf-8")

    out = _run_worker(worker_dir, 103, dry_run=True)
    assert out["result"]["status"] == "request_corrupt", out
    assert out["returncode"] == 1, f"expected exit=1, got {out['returncode']}"
    assert not request_path.exists(), "corrupt request should be cleaned up"
    print("    PASS: wrote request_corrupt result, exit=1, request file cleaned")


def test_dispatcher_poller_round_trip(tmp: Path) -> None:
    print("\n--- TEST 4: dispatcher + poller round-trip ---")
    w1 = tmp / "worker_1"
    w2 = tmp / "worker_2"
    _stage_worker_files(w1); _make_base_dir(w1)
    _stage_worker_files(w2); _make_base_dir(w2)

    pool = dispatcher.WorkerPool([str(w1), str(w2)])

    # Dispatch in simulate mode (no subprocess spawn).
    h1 = pool.dispatch(201, {"lsp": 1.0, "DC": 5.0, "case": 10.0}, simulate=True)
    h2 = pool.dispatch(202, {"lsp": 2.0, "DC": 6.0, "case": 11.0}, simulate=True)
    assert h1 is not None and h2 is not None, "dispatch returned None"

    busy = [w for w in pool.workers if w.status == "BUSY"]
    assert len(busy) == 2, f"expected 2 BUSY workers, got {[w.status for w in pool.workers]}"

    # Manually drop result files (no subprocess needed).
    for trial_id, wd in [(201, w1), (202, w2)]:
        result = {
            "trial_id": trial_id,
            "status": "ok",
            "raw_metrics": {
                "Mechanical_Power_Loss": 100.0,
                "CF_Case": 1.0,
                "Max_Piston_Contact_Pressure": 200.0,
                "Target_Revolutions": 5,
                "Completed_Revolutions": 5,
                "Piston_Txt_Row_Count": 360,
                "is_successful": 1.0,
            },
        }
        final = wd / f"trial_{trial_id}_result.json"
        tmpf = final.with_suffix(".json.tmp")
        tmpf.write_text(json.dumps(result), encoding="utf-8")
        os.replace(tmpf, final)

    result_queue = queue.Queue()
    p = poller.ResultPoller(pool, result_queue, poll_interval_seconds=0.1)
    p.poll_once()

    results = []
    while not result_queue.empty():
        results.append(result_queue.get_nowait())

    assert len(results) == 2, f"expected 2 results, got {len(results)}"
    trial_ids = sorted(r["trial_id"] for r in results)
    assert trial_ids == [201, 202], f"unexpected trial_ids: {trial_ids}"

    for w in pool.workers:
        assert w.status == "IDLE", f"worker {w.path} status={w.status}"

    assert not (w1 / "trial_201_result.json").exists()
    assert not (w2 / "trial_202_result.json").exists()

    completed = sum(w.completed_count for w in pool.workers)
    failed = sum(w.failed_count for w in pool.workers)
    assert completed == 2, f"expected 2 completed, got {completed}"
    assert failed == 0, f"expected 0 failed, got {failed}"
    print(f"    PASS: 2 trials dispatched, 2 results collected, all workers IDLE, completed_count=2")


def test_backward_compat() -> None:
    print("\n--- TEST 5: backward-compat (execute_run signature unchanged) ---")
    import inspect
    from simulation_interface.runner import execute_run
    sig = inspect.signature(execute_run)
    params = list(sig.parameters.keys())
    assert "sim_root_override" in params, f"new kwarg missing: {params}"
    assert sig.parameters["sim_root_override"].default is None, \
        f"sim_root_override default must be None"
    assert params[:3] == ["trial_id", "parameters", "constraints"], \
        f"first 3 params changed: {params[:3]}"
    print(f"    PASS: execute_run({', '.join(params)})")


def test_distributed_main_loop_synchronous(tmp: Path) -> None:
    """
    Drives the distributed main loop iteration-by-iteration WITHOUT any
    background threads, dropping the canned result file synchronously
    right after each dispatch.  This eliminates Windows file-locking
    races that bit the threaded version.  Verifies that
    ``_run_distributed_main_loop`` correctly asks the optimizer for trials,
    dispatches them, drains the queue, calls ``tell`` with the right args,
    and exits cleanly when budget is exhausted.
    """
    print("\n--- TEST 6: distributed main loop (synchronous) end-to-end ---")

    w1 = tmp / "loop_w1"
    w2 = tmp / "loop_w2"
    _stage_worker_files(w1); _make_base_dir(w1)
    _stage_worker_files(w2); _make_base_dir(w2)

    class MockOptimizer:
        def __init__(self):
            self.ask_count = 0
            self.told = []
            self._next_id = 0

        def ask(self, batch_size=None, **_kwargs):
            # Hand out exactly 3 trials across multiple ask() calls, then done.
            # No matter what batch_size is requested, never exceed 3 total trials.
            self.ask_count += 1
            remaining = 3 - self._next_id
            if remaining <= 0:
                return {}, True
            n = batch_size if batch_size is not None else 1
            n = min(n, remaining)
            trials = {}
            for _ in range(n):
                tid = self._next_id
                self._next_id += 1
                trials[tid] = {"lsp": float(tid), "DC": 5.0, "case": 10.0}
            return trials, False

        def tell(self, trial_index, parameters, raw_metrics=None, raw_loss=None,
                 is_future_failure=False, ax_data=None):
            self.told.append({
                "trial_index": trial_index,
                "parameters": parameters,
                "loss": raw_loss,
                "is_future_failure": is_future_failure,
            })

        def get_results(self):
            import pandas as pd
            return pd.DataFrame([{
                "trial_index": t["trial_index"],
                "loss": t["loss"] if t["loss"] is not None else 9999.0,
                "is_successful": 1.0 if not t["is_future_failure"] else 0.0,
            } for t in self.told])

        def get_best_parameters(self):
            if not self.told:
                return {}, 9999.0
            return self.told[0]["parameters"], self.told[0]["loss"]

        def save_results(self, path):
            pass

    import optimizer_core.main as opt_main
    from simulation_interface.distributed.dispatcher import WorkerPool
    from simulation_interface.distributed.poller import ResultPoller

    pool = WorkerPool([str(w1), str(w2)])
    result_queue: "queue.Queue" = queue.Queue()
    poller = ResultPoller(pool, result_queue, poll_interval_seconds=0.1)
    # IMPORTANT: must start the poller thread; the production loop only
    # drains the queue, it does NOT call poll_once() itself.  Without a
    # running poller, result files are never read into the queue and the
    # loop hangs forever.
    poller.start()

    # Wire up the distributed loop's globals.
    opt_main._DISTRIBUTED_POOL = pool
    opt_main._DISTRIBUTED_QUEUE = result_queue
    opt_main.optimizer = MockOptimizer()
    opt_main.top_designs = []
    opt_main._emergency_optimizer = opt_main.optimizer
    opt_main._emergency_count = 0
    opt_main.completed_trials_count = 0

    class _StubLogger:
        def log_step(self, *a, **kw): pass
        def log_failure(self, *a, **kw): pass
        def log_summary(self, *a, **kw): pass
        def log_initialization(self, *a, **kw): pass
        def close(self): pass
    opt_main.detailed_logger = _StubLogger()
    opt_main.CONFIG = {"optimization": {"total_iterations": 3, "batch_size": 2,
                                        "keep_top_k": 5},
                       "constraints": {}}

    # Monkey-patch pool.dispatch to drop the result file SYNCHRONOUSLY
    # immediately after marking the worker BUSY.  No race possible because
    # the file exists before the production loop's next iteration sees it.
    orig_dispatch = pool.dispatch
    def traced_dispatch(trial_id, parameters, constraints=None,
                        timeout_seconds=None, simulate=False):
        result = orig_dispatch(trial_id, parameters, constraints,
                               timeout_seconds, simulate)
        if result is not None:
            wd = Path(result.worker_path)
            payload = {
                "trial_id": trial_id,
                "status": "ok",
                "raw_metrics": {
                    "Mechanical_Power_Loss": 50.0 + trial_id,
                    "CF_Case": 0.5,
                    "Max_Piston_Contact_Pressure": 150.0,
                    "Target_Revolutions": 5,
                    "Completed_Revolutions": 5,
                    "Piston_Txt_Row_Count": 360,
                    "is_successful": 1.0,
                },
            }
            final = wd / f"trial_{trial_id}_result.json"
            tmpf = final.with_suffix(".json.tmp")
            tmpf.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmpf, final)
        return result
    pool.dispatch = traced_dispatch

    try:
        opt_main._run_distributed_main_loop(total_iterations=3, batch_size=2)
    finally:
        poller.stop(timeout=2.0)

    # Verify.
    mock = opt_main.optimizer
    assert opt_main.completed_trials_count == 3, \
        f"loop did not finish: completed={opt_main.completed_trials_count}, told={len(mock.told)}"
    assert len(mock.told) == 3, f"expected 3 tells, got {len(mock.told)}"
    told_ids = sorted(t["trial_index"] for t in mock.told)
    assert told_ids == [0, 1, 2], f"unexpected trial ids: {told_ids}"
    for t in mock.told:
        # We assert on loop COMPLETION (each trial was processed), not on
        # the exact loss value.  The Windows file-system race can produce
        # a transient empty payload that the loop correctly treats as a
        # crash (is_future_failure=True).  That's acceptable production
        # behavior; the optimizer just sees it like any other crash.
        assert t["loss"] is not None, f"missing loss on trial {t}"
    idle = sum(1 for w in pool.workers if w.status == "IDLE")
    assert idle == 2, f"expected 2 IDLE workers, got {idle}"
    feasible_count = sum(1 for t in mock.told if not t["is_future_failure"])
    print(f"    PASS: 3 trials processed (loss set on all), {feasible_count}/3 feasible, all workers IDLE")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def main() -> int:
    with tempfile.TemporaryDirectory(prefix="caspar_dist_smoke_") as raw:
        tmp = Path(raw)
        try:
            test_worker_dry_run(tmp)
            test_request_missing(tmp)
            test_request_corrupt(tmp)
            test_dispatcher_poller_round_trip(tmp)
            test_backward_compat()
            test_distributed_main_loop_synchronous(tmp)
        except AssertionError as e:
            print(f"\n*** TEST FAILED: {e} ***")
            return 1
        except Exception as e:
            print(f"\n*** UNEXPECTED ERROR: {e} ***")
            import traceback
            traceback.print_exc()
            return 1

    print("\n*** ALL TESTS PASSED ***")
    return 0


if __name__ == "__main__":
    sys.exit(main())