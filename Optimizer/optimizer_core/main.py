import os
import sys
import yaml
import time
import re
import math
import atexit
import signal

import concurrent.futures
import json
import logging
import queue
import subprocess
import shutil
# Force the non-GUI Agg backend BEFORE pyplot is imported.
# Default Windows backend is TkAgg, which binds Figure objects to a
# Tk event loop on the main thread.  When the optimizer's
# ThreadPoolExecutor workers' references are released (or the
# interpreter shuts down), Tkinter Variables attached to those figures
# get garbage-collected from the wrong thread and raise
#     RuntimeError: main thread is not in main loop
# plus the
#     Tcl_AsyncDelete: async handler deleted by the wrong thread
# warning.  Agg renders straight to a PNG buffer, has no Tk
# dependency, and is safe in worker threads.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
from typing import Dict, Any, List, Optional, Tuple, Union

warnings.filterwarnings(
    "ignore",
    message=".*is_successful is constant.*",
    category=UserWarning,
    module="ax"
)
warnings.filterwarnings(
    "ignore",
    message=".*all training points are infeasible.*",
    category=UserWarning,
    module="botorch"
)

# Change CWD to the parent directory where the model and inputs.txt reside
OPTIMIZER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(OPTIMIZER_DIR)
os.chdir(PARENT_DIR)

# Add OPTIMIZER_DIR to sys.path so we can import optimizer_core and simulation_interface
sys.path.insert(0, OPTIMIZER_DIR)

from optimizer_core.cost_function import get_raw_metrics, AugmentedLagrangian, calculate_loss
from optimizer_core.detailed_logger import DetailedLogger
from simulation_interface.runner import execute_run
from optimizer_core.optimizers.factory import get_optimizer

# Setup basic config first
LOG_FILE = os.path.join(OPTIMIZER_DIR, "cmd.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE)
    ]
)

# We must import Ax modules first so they register their loggers, THEN we silence them.
from ax.service.ax_client import AxClient
import ax

# Brute-force silence ALL loggers that start with 'ax' (AxClient uses many different internal loggers)
for name, logger_obj in logging.root.manager.loggerDict.items():
    if name.startswith('ax'):
        if hasattr(logger_obj, 'setLevel'):
            logger_obj.setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

def print_clean(msg=""):
    print(msg, flush=True)

def load_config() -> Dict[str, Any]:
    config_path = os.path.join(OPTIMIZER_DIR, 'config.yaml')
    config = {}
    
    # Load config.yaml if it exists (acting as a fallback/cache)
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8-sig') as f:
                config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.error(f"Failed to load {config_path}: {e}")
            config = {}
    
    inputs_path = "input.txt"
    if not os.path.exists(inputs_path):
        inputs_path = "inputs.txt"

    if os.path.exists(inputs_path):
        try:
            with open(inputs_path, 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
            
            yaml_lines = []
            search_space = {} # Always rebuild from scratch based on input.txt
            
            for line in lines:
                line_str = line.strip()
                if not line_str or line_str.startswith('//'): 
                    yaml_lines.append(line)
                    continue
                
                # Support parameter format: 1 p110_height_1_rip_bottom = (5.0, 15.0, 1.0)
                # optionally followed by a slash or other characters we ignore. 0 means disabled.
                match = re.match(r'^(0|1)?\s*([a-zA-Z0-9_]+)\s*=\s*\(([^)]+)\)', line_str)
                if match:
                    toggle = match.group(1)
                    if toggle == '0':
                        continue # Skip this parameter since it's disabled by user
                        
                    name = match.group(2).strip()
                    vals = match.group(3)
                    parts = [v.strip() for v in vals.split(',')]
                    if len(parts) >= 2:
                        start_str = parts[0]
                        start = float(start_str)
                        end = float(parts[1])
                        step = float(parts[2]) if len(parts) >= 3 else 0.0
                        
                        decimals = len(start_str.split('.')[1]) if '.' in start_str else 0
                        decimals = min(max(decimals, 0), 6) # cap between 0 and 6
                        
                        v_type = "int" if decimals == 0 else "float"
                        
                        if start == end:
                            # Handle as a fixed parameter if bounds are identical
                            search_space[name] = {
                                "type": "fixed",
                                "value": start,
                                "value_type": v_type
                            }
                        else:
                            search_space[name] = {
                                "type": "range",
                                "bounds": [start, end],
                                "step": step,
                                "decimals": decimals,
                                "value_type": v_type
                            }
                else:
                    yaml_lines.append(line)
            
            if yaml_lines:
                try:
                    import yaml as pyyaml
                    yaml_text = "".join(yaml_lines).replace('\t', '  ')
                    with open("debug_yaml.txt", "w", encoding="utf-8") as dbg:
                        dbg.write(yaml_text)
                    parsed_inputs = pyyaml.safe_load(yaml_text)
                    if parsed_inputs:
                        for key, value in parsed_inputs.items():
                            if isinstance(value, dict):
                                if key not in config: config[key] = {}
                                config[key].update(value)
                            else:
                                config[key] = value
                except Exception as e:
                    logger.error(f"Failed to parse YAML from {inputs_path}: {e}")
                    print(f"DEBUG YAML ERROR: {e}")

            if search_space:
                config['search_space'] = search_space
            elif 'search_space' in config and isinstance(config['search_space'], dict):
                # Normalize raw YAML lists back into structured dictionary
                norm_space = {}
                for param, vals in config['search_space'].items():
                    if isinstance(vals, list) and len(vals) >= 2:
                        start, end = float(vals[0]), float(vals[1])
                        step = float(vals[2]) if len(vals) >= 3 else 0.0
                        start_str = str(vals[0])
                        decimals = len(start_str.split('.')[1]) if '.' in start_str else 0
                        decimals = min(max(decimals, 0), 6)
                        v_type = "int" if decimals == 0 else "float"
                        if start == end:
                            norm_space[param] = {"type": "fixed", "value": start, "value_type": v_type}
                        else:
                            norm_space[param] = {"type": "range", "bounds": [start, end], "step": step, "decimals": decimals, "value_type": v_type}
                if norm_space:
                    config['search_space'] = norm_space
                
            logger.info(f"Loaded configuration entirely from {inputs_path}")

        except Exception as e:
            logger.error(f"Error reading {inputs_path}: {e}")
            print(f"DEBUG: Error reading {inputs_path}: {e}")
            
    print(f"DEBUG: Looked for config at absolute path: {os.path.abspath(inputs_path)}")
    print(f"DEBUG: Does input.txt exist? {os.path.exists(inputs_path)}")
    print(f"DEBUG: Loaded config keys: {list(config.keys())}")
    return config

CONFIG = load_config()

WEIGHTS = CONFIG.get('weights', {
    "Total_powerloss": 0.50,
    "Wear_depth": 0.50,
})

def evaluate_trial(parameterization: Dict[str, Any], trial_index: int) -> Dict[str, Any]:
    try:
        constraints = CONFIG.get('constraints', {})
        simulation_metrics = execute_run(trial_index, parameterization, constraints)

        raw_metrics = get_raw_metrics(simulation_metrics, parameters=parameterization, config=CONFIG)

        # Inject trial_index into raw_metrics so calculate_loss can use it for penalty
        raw_metrics['trial_index'] = trial_index

        # Calculate local penalty for consistent logging
        try:
            res = calculate_loss(raw_metrics, CONFIG)
            loss = res['loss']
            raw_metrics['is_successful'] = res.get('P_feas', 0.0)
            raw_metrics['penalty'] = res['penalty']
        except Exception:
            loss = 9999.0
            raw_metrics['is_successful'] = 0.0
            
        # Distinguish three failure modes:
        # 1. is_crash=True -> simulation didn't run at all (no data).
        #    Mark is_future_failure=True so GP learns nothing.
        # 2. is_crash=False, is_successful=0 -> simulation ran but constraints violated.
        #    Mark is_future_failure=False so GP learns the constraint boundary.
        # 3. is_crash=False, is_successful=1 -> simulation ran, constraints satisfied.
        #    Mark is_future_failure=False, normal success.
        is_crash = raw_metrics.get('is_crash', False) if raw_metrics else True
        is_success = raw_metrics.get("is_successful", 0.0) == 1.0

        if is_crash:
            status = "failed"
            is_future_failure = True
            error_msg = "Simulation crash (no data)"
        elif is_success:
            status = "success"
            is_future_failure = False
            error_msg = None
        else:
            # Simulation ran but constraints violated — informative data point.
            status = "success"
            is_future_failure = False
            error_msg = "Constraint violation (simulation ran)"

        # Apply rounding to the objective function (loss) if requested by the user
        obj_decimals = CONFIG.get('optimization', {}).get('objective_rounding_decimals')
        if obj_decimals is not None:
            try:
                loss = float(round(loss, int(obj_decimals)))
            except (ValueError, TypeError):
                pass

        return {
            "raw_metrics": raw_metrics,
            "parameters": parameterization,
            "trial_index": trial_index,
            "status": status,
            "loss": loss,
            "error": error_msg,
            "is_future_failure": is_future_failure,
        }
    except Exception as e:
        logger.error(f"Trial {trial_index} unexpected error: {e}")
        return {
            "raw_metrics": {"Total_powerloss": 9999.0, "Wear_depth": 9999.0, "is_successful": 0.0},
            "parameters": parameterization, "trial_index": trial_index, "status": "failed", "loss": 9999.0, "error": str(e),
            "is_future_failure": True,
        }

def plot_optimization_history(df: pd.DataFrame, constraints: Dict[str, Any] = None) -> None:
    if df.empty:
        return

    if constraints is None:
        constraints = {}

    if 'loss' not in df.columns:
        from optimizer_core.cost_function import AugmentedLagrangian
        lagr = AugmentedLagrangian({'constraints': constraints})
        losses = []
        for _, row in df.iterrows():
            try:
                metrics: Dict[str, float] = {}
                for key in ('Total_powerloss', 'Wear_depth', 'Target_Revolutions', 'Completed_Revolutions', 'trial_index'):
                    v = row.get(key)
                    if v is not None and not pd.isna(v):
                        metrics[key] = float(v)
                is_succ = row.get('is_successful')
                if is_succ is not None and not pd.isna(is_succ):
                    metrics['is_successful'] = float(is_succ)
                loss = lagr.calculate_penalty(metrics)
            except (OverflowError, ValueError, RuntimeWarning):
                mpl = float(row.get('Total_powerloss', 9999.0)) if row.get('Total_powerloss') is not None else 9999.0
                loss = min(mpl, 9999.0)
            losses.append(loss)
        df = df.copy()
        df['loss'] = losses

    df = df.copy()
    df['loss_plot'] = pd.to_numeric(df['loss'], errors='coerce')

    trials = df['trial_index'].tolist()
    loss = df['loss_plot'].tolist()

    is_successful = pd.to_numeric(df.get('is_successful', pd.Series([0.0] * len(df))), errors='coerce').fillna(0.0)
    is_crash = df.get('is_crash', pd.Series([False] * len(df))).fillna(False).astype(bool).tolist()

    feasible_mask = (is_successful >= 1.0) & (~pd.Series(is_crash))

    ignore_cols = {
        'trial_index', 'loss', 'loss_plot', 'generation_node', 'is_successful', 'source', 'is_crash', 'is_future_failure',
        'Final_dB_Level', 'P_feas', 'penalty', 'base', 'loss_val'
    }
    raw_params = [col for col in df.columns if col not in ignore_cols]
    
    metrics_to_bottom = [m for m in ['Total_powerloss', 'Wear_depth'] if m in raw_params]
    params = [p for p in raw_params if p not in metrics_to_bottom] + metrics_to_bottom

    import math
    import textwrap
    import matplotlib.gridspec as gridspec
    
    num_params = len(params)
    rows = math.ceil(num_params / 2.0)
    total_rows = rows + 1
    figsize = (16, 4 * total_rows)
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(total_rows, 2, figure=fig, hspace=0.35, wspace=0.15)
    
    ax0 = fig.add_subplot(gs[0, :])
    axes = [ax0]

    feasible_losses = [(t, l) for t, l, f in zip(trials, loss, feasible_mask) if f and l is not None and l < 1000.0]
    best_trial = None
    best_loss = None
    if feasible_losses:
        best_trial, best_loss = min(feasible_losses, key=lambda x: x[1])

    COLOR_SUCCESS = '#2ecc71'
    COLOR_CRASH = '#e74c3c'
    COLOR_INFEASIBLE = '#f39c12'
    COLOR_BEST = '#3498db'
    COLOR_LINE = '#bdc3c7'
    COLOR_BG = '#f8f9fa'

    sorted_pairs = sorted(zip(trials, loss, is_crash, feasible_mask.tolist() if hasattr(feasible_mask, 'tolist') else feasible_mask), key=lambda x: x[0])
    sorted_trials = [p[0] for p in sorted_pairs]
    sorted_loss = [p[1] for p in sorted_pairs]

    crashed_pairs = [(t, l) for t, l, c, _ in sorted_pairs if c and l is not None and l < 1000.0]
    infeasible_pairs = [(t, l) for t, l, c, f in sorted_pairs if (not c) and (not f) and l is not None and l < 1000.0]
    feasible_pairs = [(t, l) for t, l, c, f in sorted_pairs if (not c) and f and l is not None and l < 1000.0]

    ax0.minorticks_on()
    ax0.grid(True, which="both", ls="--", zorder=0, color='#e9ecef')

    if sorted_loss:
        ax0.plot(sorted_trials, sorted_loss, color=COLOR_LINE, linewidth=1.5, linestyle='-', zorder=1)

    if crashed_pairs:
        cx, cy = zip(*crashed_pairs)
        ax0.scatter(cx, cy, color=COLOR_CRASH, marker='x', s=100, linewidths=2, label='Crashed', zorder=2, alpha=0.5)

    if infeasible_pairs:
        ix, iy = zip(*infeasible_pairs)
        ax0.scatter(ix, iy, color=COLOR_INFEASIBLE, marker='o', s=60, label='Constraints Failed', zorder=2, alpha=0.5)

    if feasible_pairs:
        fx, fy = zip(*feasible_pairs)
        ax0.scatter(fx, fy, color=COLOR_SUCCESS, marker='o', s=80, label='Passed All Constraints', zorder=3, alpha=0.9)

    ax0.set_yscale('log')
    ax0.set_ylabel('Total Loss (Log Scale)')
    ax0.set_title('Optimization Convergence History', fontsize=14, fontweight='bold', pad=10)
    ax0.set_xlabel('Trial Index (Iteration)')

    if best_trial is not None:
        ax0.axvline(x=best_trial, color=COLOR_BEST, linestyle='--', alpha=0.8, linewidth=2, zorder=9)
        ax0.plot(best_trial, best_loss, marker='*', color=COLOR_BEST, markersize=24, markeredgecolor='black', markeredgewidth=1, zorder=10, label=f'Best Trial {int(best_trial)} (Loss:{best_loss:.2f})')

    legend_lines = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_SUCCESS, markersize=10, alpha=0.9, label='Passed All Constraints'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_INFEASIBLE, markersize=8, alpha=0.5, label='Constraints Failed'),
        plt.Line2D([0], [0], marker='x', color=COLOR_CRASH, markersize=10, markeredgewidth=2, alpha=0.5, linestyle='None', label='Crashed'),
        plt.Line2D([0], [0], marker='*', color=COLOR_BEST, markersize=16, markeredgecolor='black', linestyle='None', label='Best Feasible'),
    ]
    ax0.legend(handles=legend_lines, loc='upper right', framealpha=0.9)

    for i, param in enumerate(params):
        r_idx = (i // 2) + 1
        c_idx = i % 2
        ax = fig.add_subplot(gs[r_idx, c_idx])
        axes.append(ax)
        
        param_vals = df[param].tolist()
        is_metric = param in ('Total_powerloss', 'Wear_depth')
        
        valid_vals = []
        for pv, c in zip(param_vals, is_crash):
            if not c and pd.notna(pv):
                try:
                    pv_float = float(pv)
                    if not is_metric or pv_float < 999.0:
                        valid_vals.append(pv_float)
                except (ValueError, TypeError):
                    pass
                    
        max_valid = max(valid_vals) if valid_vals else 1.0
        min_valid = min(valid_vals) if valid_vals else 0.0
        margin = (max_valid - min_valid) * 0.05 if max_valid > min_valid else max_valid * 0.05
        plot_y_crash = max_valid + margin

        ax.minorticks_on()
        ax.grid(True, which="both", ls="--", zorder=0, color='#e9ecef')

        for t, pv, c, f in zip(trials, param_vals, is_crash, feasible_mask):
            if c:
                val = plot_y_crash if is_metric else pv
                ax.plot(t, val, marker='x', color=COLOR_CRASH, markersize=8, markeredgewidth=1.5, alpha=0.5, zorder=2)
            elif f:
                ax.plot(t, pv, marker='o', color=COLOR_SUCCESS, markersize=6, alpha=0.9, zorder=3)
            else:
                ax.plot(t, pv, marker='o', color=COLOR_INFEASIBLE, markersize=6, alpha=0.5, zorder=2)
                
        if is_metric and valid_vals:
            ax.set_ylim(min_valid - margin, plot_y_crash + margin)
        ax.set_ylabel(param, fontweight='bold')
        ax.set_xlabel('Trial Index (Iteration)')
        
        if best_trial is not None:
            ax.axvline(x=best_trial, color=COLOR_BEST, linestyle='--', alpha=0.8, linewidth=1.5, zorder=9)

    n_crashed = sum(is_crash)
    n_infeasible = sum(1 for c, f in zip(is_crash, feasible_mask) if (not c) and (not f))
    n_feasible = sum(feasible_mask)

    if best_trial is not None:
        best_row = df[df['trial_index'] == best_trial].iloc[0]
        best_params = {}
        for k, v in best_row.items():
            if k not in ignore_cols and not pd.isna(v):
                try:
                    best_params[k] = round(float(v), 2)
                except (TypeError, ValueError):
                    best_params[k] = v
                    
        # Wrap parameters string
        params_str = ", ".join([f"{k}={v}" for k, v in best_params.items()])
        wrapped_params = "\n".join(textwrap.wrap(params_str, width=100))

        constraint_text = (
            f"Constraints: is_successful >= 1.0\n"
            f"Trials: {n_feasible} feasible | {n_infeasible} constraint-failed | {n_crashed} crashed | Total: {len(df)}\n"
            f"Best: Trial {int(best_trial)} | Loss: {best_loss:.2f}\n"
            f"Best Design: {wrapped_params}"
        )
    else:
        constraint_text = (
            f"Constraints: is_successful >= 1.0\n"
            f"Trials: {n_feasible} feasible | {n_infeasible} constraint-failed | {n_crashed} crashed | Total: {len(df)}\n"
            f"No feasible designs found."
        )
        
    fig.text(0.5, -0.02, constraint_text, ha='center', va='top', fontsize=10, family='monospace',
             bbox=dict(boxstyle='round,pad=0.8', facecolor=COLOR_BG, edgecolor='#dee2e6', alpha=0.95))

    plt.savefig(os.path.join(OPTIMIZER_DIR, "optimization_progress.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Plot saved to optimization_progress.png")

_emergency_optimizer = None
_emergency_count = 0

# Distributed-worker globals (set by entry.py when CONFIG['distributed']['enabled'] == 1).
# When _DISTRIBUTED_POOL is None, the legacy in-process ThreadPoolExecutor path runs.
_DISTRIBUTED_POOL = None
_DISTRIBUTED_QUEUE = None
def _process_batch_cleanup(batch_results, is_distributed=False):
    """
    Deletes the bottom 90% (worst loss) of trial workspaces in a batch.
    Keeps the top 10% (best loss) of trial workspaces.
    """
    if not batch_results: return
    batch_results.sort(key=lambda x: x['loss'])
    num_keep = max(1, int(len(batch_results) * 0.10))
    keep_trials = set(r['trial_id'] for r in batch_results[:num_keep])
    
    for r in batch_results:
        if r['trial_id'] not in keep_trials:
            if is_distributed and r.get('worker_path'):
                folder = os.path.join(r['worker_path'], f"workspace_trial_{r['trial_id']}")
            else:
                from simulation_interface.runner import SIM_FILES_DIR
                folder = os.path.join(SIM_FILES_DIR, f"workspace_trial_{r['trial_id']}")
            try:
                if os.path.exists(folder):
                    shutil.rmtree(folder, ignore_errors=True)
                    logger.info(f"Deleted workspace for Trial {r['trial_id']} (loss={r['loss']:.4f})")
            except Exception as e:
                logger.warning(f"Failed to delete workspace {folder}: {e}")

def _consume_trial_result(trial_index: int, parameters: dict, raw_metrics: dict,
                          loss: float, status: str, error_msg: Optional[str] = None,
                          is_future_failure: bool = False) -> None:
    """
    Common post-trial bookkeeping shared by both the legacy in-process
    ThreadPoolExecutor path and the distributed-worker path.  Performs:
        * ``optimizer.tell(...)`` with the standard kwarg set
        * ``detailed_logger.log_step`` / ``log_failure``
        * ``top_designs`` update for feasible trials
        * per-trial ``print_clean`` status line
        * increments ``completed_trials_count`` and ``_emergency_count``

    Pulled out so the two paths cannot drift apart on the optimizer's
    public contract.
    """
    global completed_trials_count, top_designs, _emergency_count

    completed_trials_count += 1
    _emergency_count = completed_trials_count
    logger.info(f"Completed trial {trial_index}, count={completed_trials_count}")

    # The new optimizer.tell() will expect the dictionary of raw_metrics.
    # Pass raw_loss (penalized loss from AugmentedLagrangian) so Ax receives
    # the penalty value for constraint violations, not the raw mass.
    optimizer.tell(trial_index=trial_index,
                   parameters=parameters,
                   raw_metrics=raw_metrics,
                   raw_loss=loss,
                   is_future_failure=is_future_failure)

    # Log detailed results based on status
    if status == "success":
        detailed_logger.log_step(trial_index, parameters, raw_metrics, raw_metrics, loss)

        # Only add to top_designs if it satisfies the is_successful safety
        # flag (row count + revolution count are the remaining Caspar safety nets).
        is_feasible = raw_metrics.get("is_successful", 0.0) >= 1.0
        if is_feasible:
            top_designs.append({
                "trial_index": trial_index,
                "parameters": parameters,
                "loss": loss,
                "metrics": raw_metrics,
            })
            top_designs.sort(key=lambda x: x['loss'])
            top_designs = top_designs[:CONFIG['optimization'].get('keep_top_k', 5)]
    else:
        detailed_logger.log_failure(trial_index, parameters, error_msg or 'Unknown failure',
                                    raw_metrics, loss)

    # --- CLEAN TERMINAL OUTPUT ---
    is_success = raw_metrics.get('is_successful', 0.0) == 1.0
    if is_success:
        status_str = "success (is_successful=1)"
    elif is_future_failure:
        status_str = "failed (simulation crashed)"
    else:
        status_str = "success (is_successful=0)"
    print_clean(f"Trial {trial_index} | Loss: {loss:.2f} | {status_str}")


def _emergency_save(signame=""):
    """Save partial results on crash signal. Called by signal handler or atexit."""
    global _emergency_optimizer, _emergency_count
    sig = signame or "atexit"
    logger.warning(f"Emergency save triggered by {sig} | count={_emergency_count}")
    try:
        if _emergency_optimizer is not None:
            try:
                plot_optimization_history(_emergency_optimizer.get_results(), CONFIG.get('constraints', {}))
                logger.info("Emergency save: PNG updated")
            except Exception as e:
                logger.error(f"Emergency save PNG failed: {e}")
            try:
                _emergency_optimizer.save_results(os.path.join(OPTIMIZER_DIR, "optimization_results.json"))
                logger.info("Emergency save: results JSON saved")
            except Exception as e:
                logger.error(f"Emergency save JSON failed: {e}")
        else:
            logger.warning("Emergency save: optimizer not yet initialized, skipping")
    except Exception as e:
        logger.error(f"Emergency save failed: {e}")

def _signal_handler(signum, frame):
    sig_name = signal.Signals(signum).name
    logger.warning(f"Caught signal {sig_name} ({signum}) at line {frame.f_lineno if frame else '?'}")
    _emergency_save(sig_name)
    sys.exit(128 + signum)

# Register crash handlers
signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)
atexit.register(_emergency_save)

_DISTRIBUTED_QUEUE = queue.Queue()
_global_max_valid_loss = 100.0


# ---------------------------------------------------------------------------
# Distributed-worker main loop
# ---------------------------------------------------------------------------
def _run_distributed_main_loop(total_iterations: int, batch_size: int) -> None:
    """
    Drives the optimizer when ``_DISTRIBUTED_POOL`` is set (i.e. the user
    enabled ``distributed.enabled: 1`` in ``input.txt`` and the entry point
    started a WorkerPool + ResultPoller).

    State machine
    -------------
    * ``pending_asks``       : trials returned by ``optimizer.ask()`` but not
                               yet dispatched (because no worker was IDLE).
    * ``pending_dispatches`` : trials that have been dispatched to a worker
                               and are waiting for a result file.

    Both are disjoint.  ``ask()`` is only called when we have headroom
    (``len(pending_dispatches) < batch_size``), so the queue never grows
    without bound.
    """
    global completed_trials_count

    dist_cfg = CONFIG.get('distributed', {})
    request_timeout = float(dist_cfg.get('request_timeout_seconds', 172800))
    constraints = CONFIG.get('constraints', {})

    pending_asks: Dict[int, dict] = {}        # trial_id -> parameters
    pending_dispatches: Dict[int, Tuple[Any, dict]] = {}  # trial_id -> (DispatchHandle, parameters)
    failed_metrics = {
        "Total_powerloss": 9999.0,
        "Wear_depth": 9999.0,
        "is_successful": 0.0,
    }
    last_plot_at = 0  # completed-trial count when we last updated the PNG
    _distributed_batch_results = []

    _DIST_TRACE = os.environ.get("DIST_LOOP_TRACE", "0") == "1"
    _dist_iter = [0]
    while completed_trials_count < total_iterations or pending_dispatches or pending_asks:
        progress = False

        # 1. Drain any results that the poller thread queued up.
        while not _DISTRIBUTED_QUEUE.empty():
            try:
                qresult = _DISTRIBUTED_QUEUE.get_nowait()
            except queue.Empty:
                break
            trial_id = qresult.get('trial_id')
            if trial_id is None or trial_id not in pending_dispatches:
                # Stale result (e.g. from a timeout that already fired).
                continue
            _, params = pending_dispatches.pop(trial_id)
            raw_metrics = qresult.get('raw_metrics') or {}
            status = qresult.get('status', 'unknown')
            error_msg = qresult.get('error')
            is_future_failure = status != 'ok'

            # Compute loss the same way evaluate_trial does.
            raw_metrics['trial_index'] = trial_id
            try:
                res = calculate_loss(raw_metrics, CONFIG)
                loss = res['loss']
                raw_metrics['is_successful'] = res.get('P_feas', 0.0)
                raw_metrics['penalty'] = res['penalty']
            except Exception as e:
                logger.warning(f"[Distributed] Loss calc failed for trial {trial_id}: {e}")
                loss = 9999.0
                raw_metrics['is_successful'] = 0.0

            # Apply rounding (mirror main loop).
            obj_decimals = CONFIG.get('optimization', {}).get('objective_rounding_decimals')
            if obj_decimals is not None:
                try:
                    loss = float(round(loss, int(obj_decimals)))
                except (ValueError, TypeError):
                    pass

            global _global_max_valid_loss
            if is_future_failure or raw_metrics.get("is_crash", False):
                is_future_failure = True
                status = "failed"
                loss = _global_max_valid_loss * max(1, trial_id)
                raw_metrics['Total_powerloss'] = loss
                raw_metrics['Wear_depth'] = 0.0
                raw_metrics['is_successful'] = 0.0
            else:
                _global_max_valid_loss = max(_global_max_valid_loss, loss)

            _consume_trial_result(
                trial_index=trial_id,
                parameters=params,
                raw_metrics=raw_metrics,
                loss=loss,
                status="failed" if is_future_failure else "success",
                error_msg=error_msg,
                is_future_failure=is_future_failure,
            )
            _distributed_batch_results.append({
                "trial_id": trial_id,
                "loss": loss,
                "worker_path": handle.worker_path
            })
            progress = True

        # 2. Check for trial timeouts.
        now = time.time()
        for trial_id in list(pending_dispatches.keys()):
            handle, params = pending_dispatches[trial_id]
            if now - handle.dispatched_at > request_timeout:
                _DISTRIBUTED_POOL.mark_timeout(trial_id)
                pending_dispatches.pop(trial_id)
                logger.warning(
                    f"[Distributed] Trial {trial_id} timed out after "
                    f"{now - handle.dispatched_at:.0f}s on {handle.worker_path}; "
                    f"force-failed"
                )
                _consume_trial_result(
                    trial_index=trial_id,
                    parameters=params,
                    raw_metrics=failed_metrics,
                    loss=9999.0,
                    status="failed",
                    error_msg=f"Timeout after {request_timeout:.0f}s on {handle.worker_path}",
                    is_future_failure=True,
                )
                _distributed_batch_results.append({
                    "trial_id": trial_id,
                    "loss": 9999.0,
                    "worker_path": handle.worker_path
                })
                progress = True

        # 3. Ask for new trials if we have headroom AND budget remaining.
        n_in_flight = len(pending_asks) + len(pending_dispatches)
        if n_in_flight < batch_size and completed_trials_count < total_iterations:
            n_to_ask = min(batch_size - n_in_flight, total_iterations - completed_trials_count)
            try:
                trials_dict, optimization_complete = optimizer.ask(batch_size=n_to_ask)
            except Exception as e:
                import traceback
                logger.error(f"[Distributed] optimizer.ask() failed: {e}")
                logger.error(f"Traceback: {traceback.format_exc()}")
                break

            if not trials_dict and optimization_complete:
                # Optimizer is done; drop any un-dispatched asks.
                pending_asks.clear()
            else:
                for tid, params in trials_dict.items():
                    pending_asks[tid] = params
                logger.info(
                    f"[Distributed] Asked for {len(trials_dict)} trials. "
                    f"asks={len(pending_asks)}, dispatches={len(pending_dispatches)}"
                )

        # 4. Dispatch any pending asks (round-robin to IDLE workers).
        for trial_id in list(pending_asks.keys()):
            params = pending_asks[trial_id]
            handle = _DISTRIBUTED_POOL.dispatch(trial_id, params, constraints)
            if handle is None:
                # No IDLE worker right now -- try again next loop iteration.
                break
            pending_dispatches[trial_id] = (handle, params)
            del pending_asks[trial_id]
            logger.info(f"[Distributed] Scheduling Trial {trial_id}: {params}")
            progress = True

        # 5. Periodically update the PNG so the user sees progress.
        if completed_trials_count - last_plot_at >= max(1, batch_size):
            try:
                plot_optimization_history(optimizer.get_results(), CONFIG.get('constraints', {}))
            except Exception as e:
                logger.warning(f"[Distributed] Plot update failed: {e}")
            last_plot_at = completed_trials_count
            
            _process_batch_cleanup(_distributed_batch_results, is_distributed=True)
            _distributed_batch_results.clear()
            
            logger.info(
                f"[Distributed] Batch milestone. "
                f"Completed={completed_trials_count}/{total_iterations}, "
                f"in_flight={len(pending_dispatches)}"
            )

        # 6. Exit conditions.
        if (completed_trials_count >= total_iterations
                and not pending_dispatches
                and not pending_asks):
            break

        # 7. Sleep if no progress this iteration (avoid busy-loop when all
        #    workers are BUSY and no results have arrived yet).
        if not progress and (pending_dispatches or pending_asks):
            time.sleep(0.5)

    # Final plot update at the very end of the run.
    try:
        plot_optimization_history(optimizer.get_results(), CONFIG.get('constraints', {}))
    except Exception:
        pass


def main() -> None:
    global completed_trials_count, optimizer, top_designs, detailed_logger

    cmd_log_path = os.path.join(OPTIMIZER_DIR, "cmd.log")
    if os.path.exists(cmd_log_path):
        with open(cmd_log_path, 'w') as f:
            f.write("")
    logger.info(f"Starting Optimization Framework at {time.ctime()}")

    detailed_logger = DetailedLogger(OPTIMIZER_DIR)
    detailed_logger.log_initialization(CONFIG, WEIGHTS)

    global _emergency_optimizer, _emergency_count

    top_designs = []
    optimizer = get_optimizer(CONFIG)
    optimizer.setup_problem(CONFIG)
    _emergency_optimizer = optimizer  # enable emergency save
    _emergency_count = 0

    total_iterations = CONFIG['optimization']['total_iterations']
    batch_size = CONFIG['optimization']['batch_size']
    max_workers = CONFIG['optimization'].get('max_workers', batch_size)

    completed_trials_count = 0
    header_printed = False

    take_prev = CONFIG.get('optimization', {}).get('take_previous_trail', 0)
    prev_log = CONFIG.get('optimization', {}).get('previous_log_file', 'preivous.log')
    if take_prev == 1:
        prev_log_path = os.path.join(OPTIMIZER_DIR, prev_log)
        if os.path.exists(prev_log_path):
            logger.info(f"Loading historical trials from {prev_log_path}")
            print_clean(f"\n>>> Loading historical trials from {prev_log_path} <<<")
            with open(prev_log_path, 'r') as f:
                content = f.read()

            blocks = content.split("--- Trial ")
            max_to_load = int(CONFIG.get('optimization', {}).get('num_initial_trials', 200))

            # Collect historical trials into a list, then dispatch to
            # the optimizer's warm-start path (if it has one) or fall
            # back to per-trial tell().  Historical trials still count
            # toward total_iterations so the main loop only runs the
            # remaining new trials.
            historical_trials: List[Dict[str, Any]] = []
            for block in blocks[1:]:
                if completed_trials_count >= max_to_load:
                    break

                try:
                    lines = [line.strip() for line in block.split("\n") if line.strip()]
                    idx_str = lines[0].split("---")[0].strip()
                    if not idx_str.isdigit(): continue
                    trial_idx = int(idx_str)

                    param_line = next((l for l in lines if l.startswith("Testing Parameters:")), None)
                    if not param_line: continue
                    param_str = param_line.split("[")[1].split("]")[0]

                    params = {}
                    for p in param_str.split(","):
                        if "=" not in p: continue
                        k, v = p.split("=")
                        params[k.strip()] = float(v.strip())

                    # Crash detection: prefer the structured ``is_crash``
                    # field (current Caspar log format).  Fall back to the
                    # legacy text markers for older logs that predate the
                    # field.
                    crash_field_line = next(
                        (l for l in lines if l.startswith("- is_crash:")), None)
                    if crash_field_line is not None:
                        is_crash = float(
                            crash_field_line.split(":")[1]) >= 0.5
                    else:
                        is_crash = any(
                            "Simulation crash" in l or "FAILURE:" in l
                            for l in lines
                        )

                    if is_crash:
                        raw_metrics = {
                            "Total_powerloss": 9999.0,
                            "Wear_depth": 9999.0,
                            "is_successful": 0.0,
                            "is_crash": 1.0,
                        }
                        loss = 9999.0
                        historical_trials.append({
                            'trial_index': trial_idx,
                            'params': params,
                            'loss': loss,
                            'is_crash': True,
                            'raw_metrics': raw_metrics,
                        })
                        completed_trials_count += 1
                        continue

                    # Current Caspar log format uses these field names;
                    # legacy logs may use ``Total_Mass`` / ``Max_Disp`` /
                    # ``Factor_of_Safety`` instead.  Try the current
                    # names first, fall back to the legacy ones.
                    mass_line = next(
                        (l for l in lines
                         if l.startswith("- Total_powerloss:")
                         or l.startswith("- Mechanical_Power_Loss:")
                         or l.startswith("- Total_Mass:")),
                        None,
                    )
                    succ_line = next(
                        (l for l in lines
                         if l.startswith("- is_successful:")),
                        None,
                    )
                    wear_line = next(
                        (l for l in lines
                         if l.startswith("- Wear_depth:")),
                        None,
                    )

                    if not mass_line: continue

                    mass_key = (
                        "Total_powerloss"
                        if "- Total_powerloss:" in mass_line
                        else "Mechanical_Power_Loss"
                    )
                    raw_metrics = {
                        mass_key: float(mass_line.split(":")[1]),
                        "is_successful": float(succ_line.split(":")[1]) if succ_line else 0.0,
                        "is_crash": 0.0,
                    }
                    if wear_line is not None:
                        raw_metrics["Wear_depth"] = float(wear_line.split(":")[1])

                    loss_line = next(
                        (l for l in lines
                         if l.startswith("Total Loss for Trial")),
                        None,
                    )
                    loss = float(loss_line.split("=")[1]) if loss_line else raw_metrics[mass_key]

                    historical_trials.append({
                        'trial_index': trial_idx,
                        'params': params,
                        'loss': loss,
                        'is_crash': False,
                        'raw_metrics': raw_metrics,
                    })
                    completed_trials_count += 1

                except Exception as e:
                    logger.warning(f"Failed to parse a historical trial: {e}")

            # Dispatch to the optimizer's warm-start implementation if
            # it has one.  ``warm_start_from_history`` (currently on
            # HybridAdaptiveOptimizerStrategy) feeds the (params, loss)
            # pairs into Nevergrad's internal state (CMA mean / DE pop
            # / PSO swarm) so the next ask() is conditioned on the
            # historical trials.  Optimizers without a warm-start
            # method (e.g. the Bayesian strategy) fall back to the
            # per-trial tell() path which feeds their own internal
            # state (e.g. Ax's GP).
            if historical_trials:
                if hasattr(optimizer, 'warm_start_from_history'):
                    optimizer.warm_start_from_history(historical_trials)
                else:
                    for t in historical_trials:
                        optimizer.tell(
                            trial_index=t['trial_index'],
                            parameters=t['params'],
                            raw_metrics=t.get('raw_metrics', {}),
                            raw_loss=t['loss'],
                            is_future_failure=t['is_crash'],
                        )

            print_clean(f">>> Successfully loaded {completed_trials_count} previous trials from log! <<<\n")

            # Since we loaded historical trials, if the optimizer is bayesian LHS, we should skip its LHS queue
            # so it doesn't double-evaluate.
            if hasattr(optimizer, 'use_lhs') and optimizer.use_lhs:
                optimizer._lhs_candidates = [] # clear pending LHS queue

        else:
            print_clean(f"Warning: {prev_log_path} not found.")

    # ------------------------------------------------------------------
    # Branch: distributed workers vs. in-process executor
    # ------------------------------------------------------------------
    if _DISTRIBUTED_POOL is not None:
        _run_distributed_main_loop(total_iterations=total_iterations, batch_size=batch_size)
        logger.info("Distributed optimization loop finished. Cleaning up...")

    while completed_trials_count < total_iterations:
        current_batch_size = min(batch_size, total_iterations - completed_trials_count)
        logger.info(f"--- Asking for {current_batch_size} trials. Current count: {completed_trials_count}/{total_iterations} ---")
        try:
            trials_dict, optimization_complete = optimizer.ask(batch_size=current_batch_size)
        except Exception as e:
            import traceback
            logger.error(f"Error getting next trials: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            break

        if not trials_dict and optimization_complete: break

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            trial_indices = []
            # Ensure we don't schedule more trials than total_iterations
            for trial_index, parameters in list(trials_dict.items())[:current_batch_size]:
                logger.info(f"Scheduling Trial {trial_index}: {parameters}")
                futures.append(executor.submit(evaluate_trial, parameters, trial_index))
                trial_indices.append(trial_index)

            batch_results = []
            for future, trial_index in zip(futures, trial_indices):
                try:
                    result = future.result(timeout=172800)  # 48 hours timeout per trial
                    batch_results.append(result)
                except Exception as e:
                    fail_metrics = {"Total_powerloss": 9999.0, "Wear_depth": 9999.0, "is_successful": 0.0}
                    batch_results.append({
                        "trial_index": trial_index,
                        "parameters": {},
                        "raw_metrics": fail_metrics,
                        "loss": 9999.0,
                        "status": "failed",
                        "error": str(e),
                        "is_future_failure": True,
                    })

            global _global_max_valid_loss
            valid_losses = [r["loss"] for r in batch_results if not r.get("is_future_failure") and r.get("loss") is not None]
            if valid_losses:
                _global_max_valid_loss = max(_global_max_valid_loss, max(valid_losses))
            
            for result in batch_results:
                if result.get("is_future_failure"):
                    result["loss"] = _global_max_valid_loss * max(1, result["trial_index"])
                    result["raw_metrics"]["Total_powerloss"] = result["loss"]
                    result["raw_metrics"]["Wear_depth"] = 0.0

                _consume_trial_result(
                    trial_index=result["trial_index"],
                    parameters=result["parameters"],
                    raw_metrics=result["raw_metrics"],
                    loss=result["loss"],
                    status=result["status"],
                    error_msg=result.get("error"),
                    is_future_failure=result.get("is_future_failure", False),
                )
            
            cleanup_list = [{"trial_id": r["trial_index"], "loss": r["loss"]} for r in batch_results]
            _process_batch_cleanup(cleanup_list, is_distributed=False)

        # Update PNG after every batch
        plot_optimization_history(optimizer.get_results(), CONFIG.get('constraints', {}))
        logger.info(f"Batch complete. Completed count={completed_trials_count}/{total_iterations}")

    logger.info("Optimization Finished!")
    detailed_logger.log_summary(top_designs)
    detailed_logger.close()
    
    best_parameters, values = optimizer.get_best_parameters()
    logger.info(f"Best Parameters: {best_parameters}")
    logger.info(f"Best Metric: {values}")

    try:
        optimizer.save_results(os.path.join(OPTIMIZER_DIR, "optimization_results.json"))
    except Exception as e:
        pass

if __name__ == "__main__":
    main()