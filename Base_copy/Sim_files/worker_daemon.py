import os
import sys
import time
import glob
import subprocess
from concurrent.futures import ThreadPoolExecutor

def process_trial(trial_id):
    print(f"\n[{time.strftime('%H:%M:%S')}] Found request for trial {trial_id}. Starting worker_sim.py...")
    subprocess.run([sys.executable, "worker_sim.py", str(trial_id)])
    print(f"[{time.strftime('%H:%M:%S')}] Finished trial {trial_id}.")

def main():
    print("Worker Daemon Started.")
    print("Polling for trial_*_request.json...")
    
    # Use a thread pool to allow multiple parallel trials if dispatcher sends them
    active_trials = set()
    
    with ThreadPoolExecutor(max_workers=50) as executor:
        while True:
            requests = glob.glob("trial_*_request.json")
            for req in requests:
                try:
                    trial_id = req.split("_")[1]
                except IndexError:
                    continue
                    
                result_file = f"trial_{trial_id}_result.json"
                
                # If request exists but no result yet, and not already running
                if not os.path.exists(result_file) and trial_id not in active_trials:
                    active_trials.add(trial_id)
                    
                    # Define a callback to remove from active_trials when done
                    def done_callback(future, tid=trial_id):
                        active_trials.discard(tid)
                        
                    future = executor.submit(process_trial, trial_id)
                    future.add_done_callback(done_callback)
                    
            time.sleep(1)

if __name__ == "__main__":
    main()
