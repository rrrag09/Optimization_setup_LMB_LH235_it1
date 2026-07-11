# Distributed Caspar Optimization — Usage Guide

This document explains how to spread trial simulations across multiple drives
(C:, D:, E:, or UNC paths to remote machines) using the new distributed-worker
feature.

## What was added

| File | Type | Purpose |
|---|---|---|
| `Optimizer/simulation_interface/distributed/__init__.py` | NEW | Package init. |
| `Optimizer/simulation_interface/distributed/worker_sim.py` | NEW | Self-contained worker script that runs ONE Caspar trial on a remote drive. Invoked by the dispatcher. |
| `Optimizer/simulation_interface/distributed/dispatcher.py` | NEW | `WorkerPool` — lives in CWD, dispatches trials round-robin to IDLE workers. |
| `Optimizer/simulation_interface/distributed/poller.py` | NEW | Background thread — scans remote drives for completed result files. |
| `Optimizer/simulation_interface/distributed/SMOKE_TEST_distributed.py` | NEW | 6 end-to-end tests. All pass. |
| `Optimizer/simulation_interface/runner.py` | MODIFIED | Added `sim_root_override` kwarg to `execute_run()` (backward-compatible). |
| `Optimizer/optimizer_core/main.py` | MODIFIED | Added `_consume_trial_result()` helper, `_run_distributed_main_loop()`, and a single branch in `main()` that picks between the legacy executor path and the new distributed path. |
| `Optimizer/optimizer_core/entry.py` | MODIFIED | Starts `WorkerPool` + `ResultPoller` when `distributed.enabled: 1`; registers an `atexit` hook to stop them. |
| `input.txt` | MODIFIED | Added a `distributed:` config block. |
| `worker_dirs.txt` | NEW (template) | One absolute path per line. Lines starting with `#` are comments. |
| `setup_workers.bat` | NEW | One-time script that copies `worker_sim.py` + its 2 deps to each remote `Sim_files\` listed in `worker_dirs.txt`. |
| `run_opti.bat`, `clean_sim_files.bat`, `Optimizer\run_optim.bat` | UNTOUCHED | Top-level entry points unchanged. |
| `Sim_files\**` | UNTOUCHED | The local simulation directory is unchanged. |

## Quick start

### 1. Copy `Sim_files\` to each remote drive

For each drive you want to use, copy the entire `Sim_files\` folder
(including `IM\` and `T60_2850rpm_8bar_100d_base\`):

```powershell
# Example: copy to D: and E:
xcopy /E /I Sim_files D:\sim_node_2\Sim_files
xcopy /E /I Sim_files E:\sim_node_3\Sim_files

# Example: copy to a remote desktop (UNC path)
xcopy /E /I Sim_files \\RD-MACHINE-02\d$\sim_node_2\Sim_files
```

### 2. List your worker dirs in `worker_dirs.txt`

Edit `worker_dirs.txt` (in the parent dir, next to `input.txt`). One
absolute path per line:

```
# Real worker paths -- replace with yours
D:\sim_node_2\Sim_files
E:\sim_node_3\Sim_files
\\RD-MACHINE-02\d$\sim_node_2\Sim_files
```

UNC paths are preferred over drive letters (drive letters are session-scoped
on Windows).

### 3. Run the one-time setup script

```powershell
cd D:\DATA\Reddy\Caspar\Optimization_setup_caspar_server
setup_workers.bat
```

This copies `worker_sim.py`, `input_generator.py`, and `data_extractor.py`
into each remote `Sim_files\` folder. Re-run only if those scripts change.

### 4. Enable distributed mode in `input.txt`

Edit `input.txt` and find the new `distributed:` block (near the bottom):

```yaml
distributed:
  enabled: 1                    # <-- change to 1
  worker_dirs_file: "worker_dirs.txt"
  poll_interval_seconds: 600
  request_timeout_seconds: 43200
  stale_worker_seconds: 1800
  python_executable: ""
```

### 5. Run the optimizer as usual

```powershell
cd D:\DATA\Reddy\Caspar\Optimization_setup_caspar_server
run_opti.bat
```

The optimizer will:
- Read `worker_dirs.txt`, register each path as a worker
- Ask Nevergrad for a batch of trials (e.g. 4)
- Dispatch each trial to an IDLE worker (round-robin)
- Each worker runs `fsti_piston.exe` locally on its drive
- A background poller in CWD scans all worker dirs every 10 minutes
- When a worker writes `trial_<id>_result.json`, the poller picks it up,
  feeds the metrics back to the optimizer via the standard `tell()` path
- Repeat until `total_iterations` reached

## Configuration reference

```yaml
distributed:
  enabled: 0|1                  # Master switch. 0 = legacy in-process.
  worker_dirs_file: "worker_dirs.txt"
  poll_interval_seconds: 600    # How often CWD polls for results (lower = faster feedback, more I/O)
  request_timeout_seconds: 43200 # Force-fail a trial after this many seconds (default 12 h)
  stale_worker_seconds: 1800    # Mark a worker DEAD if its dir is unreadable for this long
  python_executable: ""         # Override python on remote (default = same as CWD)
```

## Backward compatibility

When `distributed.enabled: 0` (the default), **nothing changes**. The
existing in-process `ThreadPoolExecutor` path runs bit-identically to
before. The smoke test `TEST 5` verifies the `execute_run` signature is
unchanged. All 6 smoke tests pass.

## Smoke test

Run the full smoke test any time:

```powershell
cd D:\DATA\Reddy\Caspar\Optimization_setup_caspar_server\Optimizer
.\.venv\Scripts\python.exe simulation_interface\distributed\SMOKE_TEST_distributed.py
```

Expected output (6 tests, all PASS):
```
--- TEST 1: worker_sim dry-run happy path ---
--- TEST 2: worker_sim with no request file ---
--- TEST 3: worker_sim with corrupt request JSON ---
--- TEST 4: dispatcher + poller round-trip ---
--- TEST 5: backward-compat (execute_run signature unchanged) ---
--- TEST 6: _run_distributed_main_loop end-to-end with mocked optimizer ---
*** ALL TESTS PASSED ***
```

## How a trial flows end-to-end

```
CWD (optimizer)                                       Remote drive (worker)
─────────────────                                      ─────────────────────
optimizer.ask() → 4 trial dicts
  ↓
WorkerPool.dispatch(0, params)    ──request JSON──►    worker_sim.py 0
WorkerPool.dispatch(1, params)    ──request JSON──►    worker_sim.py 1
WorkerPool.dispatch(2, params)    ──request JSON──►    worker_sim.py 2
WorkerPool.dispatch(3, params)    ──request JSON──►    worker_sim.py 3
  ↓ (all 4 workers now BUSY)
                                                   copies T60_…_base → workspace_trial_0/
                                                   generates profile_0.txt
                                                   edits options_piston.txt
                                                   runs fsti_piston.exe (5-15 min)
                                                   extracts metrics via DataExtractor
                                                   writes trial_0_result.json
                                                   cleans workspace
                                                   exits
  ↓
[10 min later] Poller wakes, scans each worker dir
  ↓
Finds trial_0_result.json, parses, pushes to queue
  ↓
Main loop drains queue → optimizer.tell(0, metrics, loss)
  ↓
Marks worker IDLE, moves on to next batch
```

## Troubleshooting

**Worker dies mid-trial.** After `request_timeout_seconds` (default 12 h),
the dispatcher kills the subprocess and reports `is_future_failure=True`
with 9999 metrics to the optimizer. The optimizer treats it like any
other crash — no special handling needed.

**Worker dir goes offline (unplugged, network drop).** The poller can't
`os.listdir` it; after `stale_worker_seconds` (default 30 min) the
worker is marked `DEAD`. New trials skip it. If it comes back, the
poller automatically marks it `IDLE` again.

**Two CWD instances point at the same worker.** Each worker has its own
`trial_<id>_request.json` lock convention — the next trial starts only
after the previous result file is consumed. So two instances may step
on each other's toes; the simplest fix is to use disjoint worker dirs.

**Result file is corrupt or missing.** The worker writes
`trial_<id>_result.json` even on failure (with `status: "worker_exception"`
etc.), so the poller always has something to consume.

## Files changed at a glance

```
NEW:
  Optimizer/simulation_interface/distributed/__init__.py        (5 LOC)
  Optimizer/simulation_interface/distributed/worker_sim.py      (~290 LOC)
  Optimizer/simulation_interface/distributed/dispatcher.py      (~310 LOC)
  Optimizer/simulation_interface/distributed/poller.py          (~180 LOC)
  Optimizer/simulation_interface/distributed/SMOKE_TEST_distributed.py  (~330 LOC)
  worker_dirs.txt                                              (template, ~25 LOC)
  setup_workers.bat                                            (~70 LOC)
  DISTRIBUTED_README.md                                         (this file)

MODIFIED:
  Optimizer/simulation_interface/runner.py            +18 / -3 LOC
  Optimizer/optimizer_core/main.py                    +210 / -45 LOC (helper + distributed loop)
  Optimizer/optimizer_core/entry.py                   +65 / -1 LOC
  input.txt                                           +60 / 0 LOC

UNTOUCHED:
  Sim_files/**                                       (0 LOC)
  Optimizer/optimizer_core/optimizers/**              (0 LOC)
  Optimizer/optimizer_core/cost_function.py           (0 LOC)
  Optimizer/optimizer_core/batch_runner.py            (0 LOC)
  clean_sim_files.bat, run_opti.bat, run_optim.bat   (0 LOC)
```

Total net new code: **~1200 LOC** across 7 new files + 4 small modifications.
The optimizer's search algorithms (Hybrid + Bayesian) are untouched. The
cost function is untouched. The simulation interface is touched only
additively (one optional kwarg).