import os
import re
import sys
import math
import subprocess
import logging
import shutil
import time
import threading
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(PARENT_DIR)
SIM_FILES_DIR = os.path.abspath(os.path.join(PROJECT_DIR, "Sim_files"))
def get_base_sim_dir(sim_root: str) -> Optional[str]:
    if not os.path.exists(sim_root):
        return None
    for item in os.listdir(sim_root):
        if item.endswith("_base"):
            path = os.path.join(sim_root, item)
            if os.path.isdir(path):
                return path
    return None

BASE_SIM_DIR = get_base_sim_dir(SIM_FILES_DIR)

# Add optimizer_core to sys path so we can import input_generator
sys.path.append(os.path.join(PARENT_DIR, "optimizer_core"))
from input_generator import generate_profile, update_geometry_clearance

def cleanup_workspaces():
    """
    Cleans up all workspace_trial_* folders in the Sim_files directory.
    """
    if not os.path.exists(SIM_FILES_DIR):
        return
        
    logger.info(f"Cleaning up trial workspaces in {SIM_FILES_DIR}...")
    
    try:
        subprocess.run(["taskkill", "/F", "/IM", "fsti_piston.exe", "/T"], capture_output=True)
    except:
        pass

    for item in os.listdir(SIM_FILES_DIR):
        if item.startswith("workspace_trial_"):
            item_path = os.path.join(SIM_FILES_DIR, item)
            if os.path.isdir(item_path):
                for i in range(3):
                    try:
                        shutil.rmtree(item_path)
                        logger.debug(f"Removed stale workspace: {item}")
                        break
                    except Exception as e:
                        if i == 2:
                            logger.warning(f"Failed to remove stale workspace {item}: {e}")
                        time.sleep(1)

def execute_run(trial_id: int, parameters: Dict[str, Any], constraints: Dict[str, Any] = None, sim_root_override: Optional[str] = None) -> Optional[Dict[str, Optional[float]]]:
    """
    Executes a single simulation run for Caspar in an isolated workspace.

    Args:
        trial_id (int): Unique ID for the trial.
        parameters (dict): Dictionary containing generated parameter values from the optimizer.
                           Should contain 'lsp', 'DC', 'case'.
        constraints (dict, optional): Constraints mapping.
        sim_root_override (str, optional): If set, use this directory as the
            Sim_files root instead of the module-level ``SIM_FILES_DIR``.
            Allows the same code to run a trial on a remote drive for the
            distributed-worker feature.  When ``None`` (default), behavior is
            bit-identical to the original implementation.

    Returns:
        dict: Extracted metrics or error flags.
    """
    # Resolve sim root + base dir.  When no override is provided we keep the
    # exact module-level constants so existing callers see no change.
    sim_root = sim_root_override if sim_root_override else SIM_FILES_DIR
    base_sim_dir = get_base_sim_dir(sim_root)
    if not base_sim_dir:
        logger.error(f"[Trial {trial_id}] No base directory ending in '_base' found in {sim_root}")
        return None
    trial_workspace = os.path.join(sim_root, f"workspace_trial_{trial_id}")

    try:
        logger.info(f"[Trial {trial_id}] Setting up isolated workspace: {trial_workspace}")

        # 1. Create isolated workspace by copying the base folder
        if os.path.exists(trial_workspace):
            shutil.rmtree(trial_workspace)
        shutil.copytree(base_sim_dir, trial_workspace)

        # 2. Generate the profile
        input_dir = os.path.join(trial_workspace, "input")
        profile_filename = f"profile_{trial_id}.txt"
        profile_path = os.path.join(input_dir, profile_filename)
        
        lsp = parameters.get('lsp', 0.0)
        DC = parameters.get('DC', 0.0)
        case = parameters.get('case', 0.0)
        
        generate_profile(case, DC, lsp, profile_path)
        
        # 2b. Update clearance in geometry.txt
        if 'clearance' in parameters:
            ok, err = update_geometry_clearance(input_dir, parameters['clearance'])
            if not ok:
                logger.error(f"[Trial {trial_id}] Failed to update clearance: {err}")
                return None
        
        # 3. Edit options_piston.txt
        options_file = os.path.join(input_dir, "options_piston.txt")
        if not os.path.exists(options_file):
            logger.error(f"[Trial {trial_id}] options_piston.txt not found in {input_dir}")
            return None
            
        with open(options_file, 'r', encoding='utf-8-sig', errors='ignore') as f:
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
                
        with open(options_file, 'w', encoding='utf-8-sig') as f:
            f.writelines(new_lines)

        # 4. Run fsti_piston.exe
        exe_path = os.path.join(trial_workspace, "fsti_piston.exe")
        if not os.path.exists(exe_path):
            logger.error(f"[Trial {trial_id}] {exe_path} not found.")
            return None

        command = [exe_path]
        
        logger.info(f"[Trial {trial_id}] Starting Caspar Simulation...")
        
        process = subprocess.Popen(
            command,
            cwd=trial_workspace,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        
        solver_log_path = os.path.join(trial_workspace, f"solver_output_{trial_id}.log")
        with open(solver_log_path, "w", encoding="utf-8") as log_f:
            log_f.write("==================================================\n")
            log_f.write(f"CASPAR SOLVER LOG - TRIAL {trial_id}\n")
            log_f.write("==================================================\n")
            log_f.write(f"START TIME: {time.ctime()}\n")
            log_f.write("==================================================\n\n")
            log_f.flush()

            import threading
            def kill_sim():
                logger.warning(f"[Trial {trial_id}] Exceeded 48 hours! Killing process.")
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
                        log_f.write(line)
                        log_f.flush()

                err_output = process.stderr.read()
                if err_output:
                    log_f.write(f"\n--- STDERR ---\n{err_output}\n")
                    log_f.flush()

                returncode = process.wait(timeout=172800) # 48 hours timeout
            except Exception as e:
                logger.error(f"[Trial {trial_id}] Error while monitoring process: {e}")
                process.kill()
                returncode = -1
            finally:
                timer.cancel()

            if returncode == 0:
                log_f.write("\n==================================================\n")
                log_f.write(f"PROCESS COMPLETED SUCCESSFULLY AT {time.ctime()}\n")
            else:
                log_f.write("\n==================================================\n")
                log_f.write(f"PROCESS FAILED WITH EXIT CODE {returncode} AT {time.ctime()}\n")

        if returncode != 0:
            logger.error(f"[Trial {trial_id}] fsti_piston.exe finished with non-zero exit code {returncode}.")
            # Even if it failed, it might have produced partial metrics, but usually it means crash
            
        try:
            from optimizer_core.data_extractor import DataExtractor
            extractor = DataExtractor()
            metrics = extractor.extract_metrics(trial_workspace)
        except Exception as e:
            logger.error(f"[Trial {trial_id}] Failed to extract metrics: {e}")
            metrics = None
        
        return metrics

    except Exception as e:
        logger.error(f"[Trial {trial_id}] Error during execution: {e}")
        return None
