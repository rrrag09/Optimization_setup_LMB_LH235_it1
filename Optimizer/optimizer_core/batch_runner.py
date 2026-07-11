import os
import sys
import time
import itertools
import concurrent.futures
import json
import logging
import numpy as np

# Change CWD to the parent directory where the model and inputs.txt reside
OPTIMIZER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(OPTIMIZER_DIR)
os.chdir(PARENT_DIR)

sys.path.insert(0, OPTIMIZER_DIR)

from optimizer_core.main import load_config, print_clean, evaluate_trial
from optimizer_core.detailed_logger import DetailedLogger

logger = logging.getLogger(__name__)

def generate_combinations(search_space):
    param_names = []
    param_values = []
    
    for name, config in search_space.items():
        param_names.append(name)
        start, end = config['bounds']
        step = config.get('step', 1.0)
        
        # Prevent infinite loops on step 0
        if step == 0:
            step = 1.0
            
        # Generate range including the end point if it matches the step
        # Add a tiny epsilon to end to ensure the exact boundary is included due to floating point issues
        vals = np.arange(start, end + 1e-9, step)
        
        if config.get('value_type') == 'int':
            vals = np.round(vals).astype(int)
            
        param_values.append(vals.tolist())
        
    all_combinations = list(itertools.product(*param_values))
    
    dicts = []
    for combo in all_combinations:
        dicts.append(dict(zip(param_names, combo)))
        
    return dicts

def main():
    logger.info(f"Starting Batch Run (Grid Search) Framework at {time.ctime()}")
    logger.info("Detailed logs are saved to Optimizer/cmd.log")

    CONFIG = load_config()
    WEIGHTS = CONFIG.get('weights', {
        "Mechanical_Power_Loss":        0.50,
        "CF_Case":                       0.25,
        "Max_Piston_Contact_Pressure":   0.25,
    })
    
    search_space = CONFIG.get('search_space', {})
    if not search_space:
        logger.error("No search space defined.")
        return

    combinations = generate_combinations(search_space)
    total_trials = len(combinations)
    logger.info(f"Total combinations to evaluate: {total_trials}")

    detailed_logger = DetailedLogger(OPTIMIZER_DIR)
    detailed_logger.log_initialization(CONFIG, WEIGHTS)

    top_designs = []
    max_workers = CONFIG.get('optimization', {}).get('max_workers', 4)

    header_printed = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for trial_index, parameters in enumerate(combinations):
            logger.info(f"Scheduling Trial {trial_index}: {parameters}")
            future = executor.submit(evaluate_trial, parameters, trial_index)
            futures[future] = trial_index

        for future in concurrent.futures.as_completed(futures):
            trial_index = futures[future]
            try:
                result = future.result()
                if result.get("status") == "success":
                    detailed_logger.log_step(trial_index, result['parameters'], result['metrics'], result['breakdown'], result['loss'])
                    
                    top_designs.append({
                        "trial_index": trial_index, 
                        "parameters": result['parameters'], 
                        "loss": result['loss'], 
                        "breakdown": result['breakdown']
                    })
                    top_designs.sort(key=lambda x: x['loss'])
                    if len(top_designs) > CONFIG.get('optimization', {}).get('keep_top_k', 5):
                        top_designs = top_designs[:CONFIG.get('optimization', {}).get('keep_top_k', 5)]
                    
                    # --- CLEAN TERMINAL OUTPUT ---
                    if not header_printed:
                        params_keys = list(result['parameters'].keys())
                        header_str = " | ".join([f"{k:^20}" for k in params_keys]) + " | " + f"{'Final_dB_Level':^15}" + " | " + f"{'Total_Mass':^15}"
                        print_clean("-" * len(header_str))
                        print_clean(header_str)
                        print_clean("-" * len(header_str))
                        header_printed = True
                    
                    params_keys = list(result['parameters'].keys())
                    mass_val = result.get('metrics', {}).get('Total_Mass', 'N/A')
                    mass_str = f"{mass_val:^15.2f}" if isinstance(mass_val, (int, float)) else f"{str(mass_val):^15}"
                    row_str = " | ".join([f"{result['parameters'][k]:^20.2f}" if isinstance(result['parameters'][k], (float, int)) else f"{str(result['parameters'][k]):^20}" for k in params_keys]) + " | " + f"{result['loss']:^15.2f}" + " | " + mass_str
                    print_clean(row_str)
                else:
                    detailed_logger.log_failure(trial_index, result.get('parameters', {}), result.get('error', 'Unknown Error'), result.get('metrics', {}))
                    print_clean(f"Trial {trial_index} Failed: {result.get('error', 'Unknown Error')}")
            except Exception as e:
                detailed_logger.log_failure(trial_index, {}, str(e), {})
                print_clean(f"Trial {trial_index} Encountered Exception: {str(e)}")

    logger.info("Batch Run Finished!")
    detailed_logger.log_summary(top_designs)
    detailed_logger.close()
    
    if top_designs:
        best = top_designs[0]
        logger.info("Batch Run Finished!")
        logger.info(f"Best Final_dB_Level: {best['loss']} from Trial {best['trial_index']}")
    else:
        logger.info("Batch Run Finished! No successful trials.")

if __name__ == "__main__":
    main()