import os
import sys
import re

# Add Optimizer dir to path
sys.path.insert(0, r'Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\Optimizer')

from optimizer_core.main import plot_optimization_history
import yaml

log_path = r'Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\Optimizer\optimization_run_20260712_135333.log'

with open(r'Z:\ServerSim\03LMB\LH235\Optimization_setup_caspar_server\Optimizer\input.txt', 'r') as f:
    config = yaml.safe_load(f)

results = []
current_trial = {}

with open(log_path, 'r') as f:
    lines = f.readlines()

for line in lines:
    line = line.strip()
    if line.startswith('--- Trial '):
        if current_trial:
            results.append(current_trial)
        current_trial = {}
        trial_num = int(line.split()[2])
        current_trial['trial_index'] = trial_num
    
    elif line.startswith('Testing Parameters:'):
        params_str = line.split('[')[1].split(']')[0]
        for p in params_str.split(','):
            k, v = p.split('=')
            current_trial[k.strip()] = float(v.strip())
            
    elif line.startswith('- Total_powerloss:'):
        current_trial['Total_powerloss'] = float(line.split(':')[1].strip())
        
    elif line.startswith('- Wear_depth:'):
        current_trial['Wear_depth'] = float(line.split(':')[1].strip())
        
    elif line.startswith('- is_successful:'):
        current_trial['is_successful'] = float(line.split(':')[1].strip())
        
    elif line.startswith('FAILURE:'):
        current_trial['is_crash'] = True
        current_trial['is_successful'] = 0.0

if current_trial:
    results.append(current_trial)

if results:
    print(f'Parsed {len(results)} trials. Generating plot...')
    plot_optimization_history(results, config.get('constraints', {}))
    print('Plot successfully generated!')
else:
    print('No trials found.')
