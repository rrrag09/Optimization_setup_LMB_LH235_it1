import os
import sys
import queue
import atexit

OPTIMIZER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, OPTIMIZER_DIR)

from optimizer_core.main import load_config
import optimizer_core.main as opt_main
import optimizer_core.batch_runner as batch_main
from simulation_interface.runner import cleanup_workspaces


# ---------------------------------------------------------------------------
# Distributed-worker lifecycle helpers (opt-in via CONFIG['distributed'])
# ---------------------------------------------------------------------------
def _parse_worker_dirs_file(path: str) -> list:
    """
    Read a worker_dirs.txt-style file.  Returns a list of non-empty,
    non-comment, absolute-path strings.
    """
    if not path or not os.path.isfile(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            out.append(os.path.abspath(line))
    return out


def _maybe_start_distributed(config: dict):
    """
    If ``config['distributed']['enabled'] == 1``, instantiate the
    ``WorkerPool`` + ``ResultPoller``, register an ``atexit`` hook to stop
    them cleanly, and return ``(pool, result_queue)``.  Otherwise return
    ``(None, None)``.
    """
    dist_cfg = config.get("distributed") or {}
    if int(dist_cfg.get("enabled", 0)) != 1:
        return None, None

    # Lazy import so the existing (non-distributed) code path doesn't pay
    # the import cost.
    from simulation_interface.distributed.dispatcher import WorkerPool
    from simulation_interface.distributed.poller import ResultPoller

    # Worker dirs: from explicit list OR from file path.
    workers_file = dist_cfg.get("worker_dirs_file") or "worker_dirs.txt"
    # Resolve relative to PARENT_DIR (where input.txt lives), same as main.py.
    parent_dir = os.path.dirname(OPTIMIZER_DIR)
    if not os.path.isabs(workers_file):
        workers_file = os.path.join(parent_dir, workers_file)
    worker_paths = _parse_worker_dirs_file(workers_file)
    if not worker_paths:
        raise RuntimeError(f"[Distributed] ERROR: enabled=1 but no worker paths found in {workers_file}. "
                           "Please add valid worker paths or set distributed.enabled: 0 in input.txt.")

    # Pre-flight verification of all worker nodes
    verification_failed = False
    for wp in worker_paths:
        if not os.path.isdir(wp):
            print(f"[Distributed] ERROR: Worker directory does not exist: {wp}", flush=True)
            verification_failed = True
            continue
            
        required_items = [
            "worker_sim.py",
            "input_generator.py",
            "data_extractor.py"
        ]
        for item in required_items:
            if not os.path.exists(os.path.join(wp, item)):
                print(f"[Distributed] ERROR: Missing required item '{item}' in worker dir: {wp}", flush=True)
                verification_failed = True
                
        # Dynamically check for a base folder ending in _base
        has_base = False
        try:
            for item in os.listdir(wp):
                if item.endswith("_base") and os.path.isdir(os.path.join(wp, item)):
                    has_base = True
                    break
        except Exception:
            pass
            
        if not has_base:
            print(f"[Distributed] ERROR: Missing required item '..._base' directory in worker dir: {wp}", flush=True)
            verification_failed = True
                
    if verification_failed:
        raise RuntimeError("[Distributed] ERROR: Pre-flight check failed! Ensure all worker nodes have the "
                           "required Python scripts and the base simulation folder, or disable distributed mode.")

    py_exe = dist_cfg.get("python_executable") or None
    pool = WorkerPool(
        worker_paths=worker_paths,
        python_executable=py_exe,
        stale_worker_seconds=float(dist_cfg.get("stale_worker_seconds", 1800)),
        worker_timeout_seconds=float(dist_cfg.get("request_timeout_seconds", 172800)),
        use_remote_daemons=int(dist_cfg.get("remote_daemons", 0)) == 1,
        capacity_per_worker=int(dist_cfg.get("workers_per_node", 1)),
    )
    result_queue: "queue.Queue" = queue.Queue()
    poll_interval = float(dist_cfg.get("poll_interval_seconds", 600))
    poller = ResultPoller(
        pool=pool,
        result_queue=result_queue,
        poll_interval_seconds=poll_interval,
        stale_worker_seconds=float(dist_cfg.get("stale_worker_seconds", 1800)),
    )
    poller.start()

    print(f"[Distributed] WorkerPool started with {len(pool)} workers "
          f"(poll every {poll_interval:.0f}s)", flush=True)
    for w in pool.workers:
        print(f"  - {w.path}  [{w.status}]", flush=True)

    def _shutdown():
        try:
            poller.stop(timeout=3.0)
        except Exception:
            pass

    atexit.register(_shutdown)
    return pool, result_queue


def main():
    # 1. Cleanup stale workspaces before starting (CWD-local only).
    cleanup_workspaces()

    config = load_config()

    # 2. Distributed-worker lifecycle: start poller thread if configured.
    worker_pool, result_queue = _maybe_start_distributed(config)
    # Expose to main.py / batch_runner.py via a module-level reference.
    opt_main._DISTRIBUTED_POOL = worker_pool
    opt_main._DISTRIBUTED_QUEUE = result_queue

    # 3. Check if batch search is enabled
    optimizers = config.get('optimization', {}).get('optimizers', {})

    if optimizers.get('batch_search') == 1:
        batch_main.main()
    else:
        opt_main.main()


if __name__ == "__main__":
    main()