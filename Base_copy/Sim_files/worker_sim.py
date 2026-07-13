"""
worker_sim.py
=============

Self-contained worker that runs ONE Caspar trial on a remote drive.
Invoked by ``dispatcher.py`` (in CWD) as a detached subprocess.

Usage
-----
    python worker_sim.py <trial_id> [--dry-run]

Reads
-----
    ./trial_<trial_id>_request.json    (written by dispatcher.py)

Writes
------
    ./trial_<trial_id>_result.json     (read by poller.py)
    ./worker_<trial_id>.log            (human-readable trail)

Dependencies on the remote drive
--------------------------------
This script must be copied ALONGSIDE these two files into the remote
``Sim_files`` directory by the one-time setup script:

    worker_sim.py        <- this file
    input_generator.py   <- from Optimizer/optimizer_core/
    data_extractor.py    <- from Optimizer/optimizer_core/

It imports them directly by adding its own directory to ``sys.path``
(the same pattern ``simulation_interface/runner.py`` uses).

Trial flow (mirrors ``runner.py::execute_run``)
-----------------------------------------------
1.  Read ``trial_<id>_request.json``.
2.  Copy ``03_LH235_POKC_300dp_2600n_92VG_Tin40_newBushing_base`` -> ``workspace_trial_<id>``.
3.  ``generate_profile(case, DC, lsp, profile_<id>.txt)``.
4.  Rewrite ``options_piston.txt`` ``McrK_file`` line to point at the profile.
5.  Run ``workspace_trial_<id>/fsti_piston.exe`` (skipped in --dry-run).
6.  ``DataExtractor().extract_metrics(workspace)`` to get metrics.
7.  Write ``trial_<id>_result.json``.
8.  Remove workspace, remove request file, exit.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# Path setup: this script lives in the remote Sim_files dir alongside
# input_generator.py and data_extractor.py (copied by the setup script).
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

from input_generator import generate_profile  # noqa: E402
from data_extractor import DataExtractor       # noqa: E402

def get_base_dir_name(sim_root: str) -> str:
    if os.path.exists(sim_root):
        for item in os.listdir(sim_root):
            if item.endswith("_base"):
                path = os.path.join(sim_root, item)
                if os.path.isdir(path):
                    return item
    return None

BASE_DIR_NAME = get_base_dir_name(_THIS_DIR)


# ---------------------------------------------------------------------------
# Helpers (lifted verbatim from runner.py::execute_run lines 90-106)
# ---------------------------------------------------------------------------
def edit_options_piston_txt(input_dir: str, profile_filename: str):
    """
    Rewrite the ``McrK_file`` line in ``options_piston.txt`` to point at the
    new profile.  Returns ``(ok, error_message)``.

    Identical logic to ``runner.py:90-106`` so the worker is bit-compatible
    with the in-process path.
    """
    options_file = os.path.join(input_dir, "options_piston.txt")
    if not os.path.exists(options_file):
        return False, f"options_piston.txt not found in {input_dir}"

    with open(options_file, "r", encoding="utf-8-sig", errors="ignore") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        if line.strip().startswith("McrK_file"):
            parts = line.split()
            if len(parts) >= 2:
                new_line = f"{parts[0]}\t./input/{profile_filename}\n"
                new_lines.append(new_line)
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)

    with open(options_file, "w", encoding="utf-8-sig") as f:
        f.writelines(new_lines)
    return True, None


def update_geometry_clearance(input_dir: str, clearance: float):
    """
    Reads geometry.txt, finds dK, computes dZ = dK + clearance, 
    and writes back the updated dZ to geometry.txt.
    """
    geom_path = os.path.join(input_dir, "geometry.txt")
    if not os.path.exists(geom_path):
        return False, f"geometry.txt not found at {geom_path}"
    
    try:
        with open(geom_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        dk_val = 29.0
        for line in lines:
            if line.strip().startswith('dK\t') or line.strip().startswith('dK '):
                parts = line.split()
                if len(parts) >= 2:
                    try: dk_val = float(parts[1])
                    except: pass
                    
        new_dz = dk_val + float(clearance)
        
        for i, line in enumerate(lines):
            if line.strip().startswith('dZ\t') or line.strip().startswith('dZ '):
                indent = line[:len(line) - len(line.lstrip())]
                lines[i] = f"{indent}dZ\t{new_dz:.6f}\n"
                break
                
        with open(geom_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)
            
        return True, ""
    except Exception as e:
        return False, str(e)


def _run_exe_blocking(exe_path: str, cwd: str, log_path: str, trial_id: int) -> int:
    """
    Run ``exe_path`` with cwd=cwd, stream stdout/stderr into ``log_path``.
    Returns the process exit code (matches ``runner.py:118-150`` semantics).
    """
    with open(log_path, "w", encoding="utf-8") as logf:
        logf.write("==================================================\n")
        logf.write(f"WORKER LOG - TRIAL {trial_id}\n")
        logf.write("==================================================\n")
        logf.write(f"START TIME: {time.ctime()}\n")
        logf.write(f"EXE: {exe_path}\n")
        logf.write(f"CWD: {cwd}\n")
        logf.write("==================================================\n\n")
        logf.flush()

        process = subprocess.Popen(
            [exe_path],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        import threading
        def kill_sim():
            logf.write(f"\n[Trial {trial_id}] Exceeded 48 hours! Killing process.\n")
            try:
                process.kill()
            except:
                pass
                
        timer = threading.Timer(172800, kill_sim)
        timer.start()

        try:
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    logf.write(line)
                    logf.flush()

            err_output = process.stderr.read()
            if err_output:
                logf.write(f"\n--- STDERR ---\n{err_output}\n")
                logf.flush()

            returncode = process.wait(timeout=172800)  # 48-hour cap
        except Exception as e:
            logf.write(f"\nFATAL: {e}\n")
            logf.flush()
            try:
                process.kill()
            except Exception:
                pass
            returncode = -1
        finally:
            timer.cancel()

        logf.write("\n==================================================\n")
        logf.write(f"END: exit={returncode} at {time.ctime()}\n")
        logf.write("==================================================\n")
        return returncode


def _canned_success_metrics() -> dict:
    """
    Metrics returned by --dry-run.  Shaped to match ``DataExtractor.extract_metrics``
    output so downstream cost-function code paths behave identically.
    """
    return {
        "Total_powerloss": 100.0,
        "Wear_depth": 1.0,
        "Target_Revolutions": 5,
        "Completed_Revolutions": 5,
        "Piston_Txt_Row_Count": 360,
        "is_successful": 1.0,
    }


def run_trial(trial_id: int, params: dict, dry_run: bool = False):
    """
    Execute one Caspar trial in an isolated workspace.
    Returns ``(metrics_dict_or_None, error_string_or_None)``.
    """
    if not BASE_DIR_NAME:
        return None, f"No base directory ending in '_base' found in {_THIS_DIR}"
    base = os.path.join(_THIS_DIR, BASE_DIR_NAME)

    workspace = os.path.join(_THIS_DIR, f"workspace_trial_{trial_id}")
    log_path = os.path.join(_THIS_DIR, f"worker_{trial_id}.log")

    # 1. Copy base -> workspace (always — even in dry-run, so paths exist)
    if os.path.exists(workspace):
        shutil.rmtree(workspace, ignore_errors=True)
    shutil.copytree(base, workspace)

    try:
        # 2. Generate profile
        input_dir = os.path.join(workspace, "input")
        profile_filename = f"profile_{trial_id}.txt"
        profile_path = os.path.join(input_dir, profile_filename)

        case = float(params.get("case", 0.0))
        DC = float(params.get("DC", 0.0))
        lsp = float(params.get("lsp", 0.0))
        generate_profile(case, DC, lsp, profile_path)

        # 2b. Update clearance in geometry.txt
        if "clearance" in params:
            ok, err = update_geometry_clearance(input_dir, float(params["clearance"]))
            if not ok:
                return None, f"Failed to update clearance: {err}"

        # 3. Edit options_piston.txt
        ok, err = edit_options_piston_txt(input_dir, profile_filename)
        if not ok:
            return None, err

        # 4. Run fsti_piston.exe (or fake it in dry-run)
        exe_path = os.path.join(workspace, "fsti_piston.exe")
        if not os.path.exists(exe_path):
            return None, f"exe not found: {exe_path}"

        if dry_run:
            # Just touch the log so the poller can see we ran.
            with open(log_path, "w") as logf:
                logf.write(f"[dry-run] trial {trial_id} params={params}\n")
            metrics = _canned_success_metrics()
        else:
            returncode = _run_exe_blocking(exe_path, workspace, log_path, trial_id)
            if returncode != 0:
                # Try to extract partial metrics; usually None on a hard crash.
                pass
            try:
                metrics = DataExtractor().extract_metrics(workspace)
            except Exception as e:
                return None, f"DataExtractor failed: {e}"
            if metrics is None:
                return None, f"fsti_piston.exe exited {returncode}, no metrics extracted"

        return metrics, None
    except Exception as e:
        return None, f"Unexpected error: {e}"
# Entry point
# ---------------------------------------------------------------------------
def _write_result(result_path: str, payload: dict) -> None:
    """Atomically write a JSON result so the poller never sees a half-file."""
    tmp = result_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, result_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Distributed Caspar worker")
    parser.add_argument("trial_id", type=int, help="Unique trial ID")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip fsti_piston.exe, write a canned success result")
    args = parser.parse_args()

    trial_id = args.trial_id
    request_path = os.path.join(_THIS_DIR, f"trial_{trial_id}_request.json")
    result_path = os.path.join(_THIS_DIR, f"trial_{trial_id}_result.json")

    # --- Read request ---
    if not os.path.exists(request_path):
        _write_result(result_path, {
            "trial_id": trial_id,
            "status": "request_missing",
            "raw_metrics": {},
            "error": f"Request file missing: {request_path}",
        })
        return 1

    try:
        with open(request_path, "r") as f:
            job = json.load(f)
    except Exception as e:
        _write_result(result_path, {
            "trial_id": trial_id,
            "status": "request_corrupt",
            "raw_metrics": {},
            "error": f"Failed to parse request JSON: {e}",
        })
        try:
            os.remove(request_path)
        except OSError:
            pass
        return 1

    params = job.get("parameters", {}) or {}

    # --- Run trial ---
    try:
        metrics, err = run_trial(trial_id, params, dry_run=args.dry_run)
    except Exception as e:
        _write_result(result_path, {
            "trial_id": trial_id,
            "status": "worker_exception",
            "raw_metrics": {},
            "error": f"{e}\n{traceback.format_exc()}",
        })
        try:
            os.remove(request_path)
        except OSError:
            pass
        return 1

    # --- Write result ---
    if metrics is None:
        _write_result(result_path, {
            "trial_id": trial_id,
            "status": "simulation_failed",
            "raw_metrics": {},
            "error": err or "Simulation returned no metrics",
        })
    else:
        _write_result(result_path, {
            "trial_id": trial_id,
            "status": "ok",
            "raw_metrics": metrics,
        })

    # Consume the request file so the dispatcher knows we're done.
    try:
        os.remove(request_path)
    except OSError:
        pass

    return 0 if metrics is not None else 2


if __name__ == "__main__":
    sys.exit(main())