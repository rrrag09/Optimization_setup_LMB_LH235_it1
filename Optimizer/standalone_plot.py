import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import textwrap
from typing import Dict, Any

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
                for key in ('Total_powerloss', 'Wear_depth'):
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

    ax0.grid(True, which='both', ls='--', zorder=0, color='#e9ecef')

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

        ax.grid(True, which='both', ls='--', zorder=0, color='#e9ecef')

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
        best_row = df[df["trial_index"] == best_trial].iloc[0]
        best_params = {}
        for k, v in best_row.items():
            if k not in ignore_cols and not pd.isna(v):
                try:
                    best_params[k] = round(float(v), 2)
                except (TypeError, ValueError):
                    best_params[k] = v
                    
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
        
    fig.text(0.5, -0.02, constraint_text, ha="center", va="top", fontsize=10, family="monospace",
             bbox=dict(boxstyle="round,pad=0.8", facecolor=COLOR_BG, edgecolor="#dee2e6", alpha=0.95))

    plt.savefig(r"Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\Optimizer\optimization_progress.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

import yaml
sys.path.insert(0, r'Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\Optimizer')
log_path = r"Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\Optimizer\optimization_run_20260712_135333.log"
with open(r"Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\input.txt", "r") as f:
    config = yaml.safe_load(f)

results = []
current_trial = {}
with open(log_path, "r") as f:
    for line in f:
        line = line.strip()
        if line.startswith("--- Trial "):
            if current_trial:
                results.append(current_trial)
            current_trial = {}
            current_trial["trial_index"] = int(line.split()[2])
        elif line.startswith("Testing Parameters:"):
            params_str = line.split("[")[1].split("]")[0]
            for p in params_str.split(","):
                k, v = p.split("=")
                current_trial[k.strip()] = float(v.strip())
        elif line.startswith("- Total_powerloss:"):
            current_trial["Total_powerloss"] = float(line.split(":")[1].strip())
        elif line.startswith("- Wear_depth:"):
            current_trial["Wear_depth"] = float(line.split(":")[1].strip())
        elif line.startswith("- is_successful:"):
            current_trial["is_successful"] = float(line.split(":")[1].strip())
        elif line.startswith("FAILURE:"):
            current_trial["is_crash"] = True
            current_trial["is_successful"] = 0.0
if current_trial:
    results.append(current_trial)

if results:
    df = pd.DataFrame(results)
    plot_optimization_history(df, config.get("constraints", {}))
    print("Done plotting manually!")
