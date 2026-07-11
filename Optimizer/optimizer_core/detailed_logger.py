import os
import time
from typing import Dict, Any, List

class DetailedLogger:
    def __init__(self, work_dir: str):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(work_dir, f"optimization_run_{timestamp}.log")
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        self.file = open(self.filepath, "w", encoding="utf-8")

        self.txt_filepath = os.path.join(work_dir, f"optimization_results_{timestamp}.txt")
        self.txt_file = open(self.txt_filepath, "w", encoding="utf-8")
        self.txt_header_written = False

    def close(self):
        if self.file:
            self.file.close()
        if hasattr(self, 'txt_file') and self.txt_file:
            self.txt_file.close()

    def _write(self, text: str):
        self.file.write(text + "\n")
        self.file.flush() # Ensure data is written immediately

    def _write_txt(self, trial_index: int, parameters: Dict[str, Any], power_loss: Any, total_loss: Any, status: str):
        if not self.txt_header_written and parameters:
            self.param_keys = list(parameters.keys())
            headers = ["Trial"] + self.param_keys + ["Mechanical_Power_Loss", "Total_Loss", "Status"]
            self.txt_file.write("\t".join(headers) + "\n")
            self.txt_header_written = True

        if not hasattr(self, 'param_keys'):
            return # Cannot log until we know the parameter structure

        loss_str = f"{power_loss:.2f}" if isinstance(power_loss, (float, int)) else str(power_loss)
        db_str = f"{total_loss:.2f}" if isinstance(total_loss, (float, int)) else str(total_loss)
        
        row = [str(trial_index)] + [str(parameters.get(k, "N/A")) for k in self.param_keys] + [loss_str, db_str, status]
        self.txt_file.write("\t".join(row) + "\n")
        self.txt_file.flush()

    def log_initialization(self, config: Dict[str, Any], weights: Dict[str, float]):
        self._write("=" * 60)
        self._write(f"STARTING OPTIMIZATION RUN AT {time.ctime()}")
        self._write("=" * 60)
        self._write("")

        self._write("1. USER CONFIGURATION")
        self._write("-" * 30)

        self._write("User-defined Parameter Ranges:")
        if 'search_space' in config:
            for param, details in config['search_space'].items():
                if details.get('type') == 'range':
                    bounds = details.get('bounds', [])
                    self._write(f"  - {param}: Min = {bounds[0]}, Max = {bounds[1]}")

        self._write("")
        self._write("Cost Function Weights Set by User:")
        for component, weight in weights.items():
            self._write(f"  - {component}: {weight}")

        self._write("")
        self._write("Optimization Settings:")
        if 'optimization' in config:
            opt = config['optimization']
            self._write(f"  - Total Iterations: {opt.get('total_iterations')}")
            self._write(f"  - Batch Size: {opt.get('batch_size')}")

        self._write("")
        self._write("=" * 60)
        self._write("EXECUTION LOGS")
        self._write("=" * 60)
        self._write("")

    def log_step(self, trial_index: int, parameters: Dict[str, Any], metrics: Dict[str, float], breakdown: Dict[str, Any], total_loss: float):
        self._write_txt(trial_index, parameters, metrics.get("Mechanical_Power_Loss", "N/A"), total_loss, "Success")
        self._write(f"--- Trial {trial_index} ---")

        # Parameters
        param_str = ", ".join([f"{k} = {v}" for k, v in parameters.items()])
        self._write(f"Testing Parameters: [{param_str}]")

        # Status
        self._write("Simulation completed successfully.")
        if "Mechanical_Power_Loss" in metrics:
            mass_val = metrics["Mechanical_Power_Loss"]
            mass_str = f"{mass_val:.2f}" if isinstance(mass_val, (float, int)) else str(mass_val)
            self._write(f"Mechanical Power Loss: {mass_str}")

        # Metrics (formerly Breakdown)
        self._write("Recorded Metrics:")
        for component, raw_val in metrics.items():
            if isinstance(raw_val, (float, int)):
                self._write(f"  - {component}: {raw_val:.2f}")
            else:
                self._write(f"  - {component}: {raw_val}")

        self._write(f"Total Loss for Trial {trial_index} = {total_loss:.2f}")
        self._write("-" * 30)
        self._write("")

    def log_failure(self, trial_index: int, parameters: Dict[str, Any], error_message: str, metrics: Dict[str, Any] = None, loss: float = None):
        if metrics is None:
            metrics = {}
        
        status_message = f"Failed: {error_message}"
        final_loss = loss if loss is not None else 9999.0 # Default to 9999.0 for logging
        
        self._write_txt(trial_index, parameters, metrics.get("Mechanical_Power_Loss", "N/A"), final_loss, status_message)
        
        self._write(f"--- Trial {trial_index} ---")
        param_str = ", ".join([f"{k} = {v}" for k, v in parameters.items()])
        self._write(f"Testing Parameters: [{param_str}]")
        self._write(f"FAILURE: Simulation failed for these parameters.")
        self._write(f"Error: {error_message}")
        if loss is not None:
            self._write(f"Assigned Penalty Cost: {loss:.2f}")
        else:
            self._write("Assigning penalty cost (Sentinel value).")
        self._write("-" * 30)
        self._write("")

    def log_summary(self, top_designs: List[Dict[str, Any]]):
        self._write("=" * 60)
        self._write("FINAL OPTIMIZATION SUMMARY")
        self._write("=" * 60)
        self._write("")

        self._write(f"Top {len(top_designs)} Best Designs Found:")
        self._write("")

        for i, design in enumerate(top_designs):
            rank = i + 1
            params = design.get('parameters', {})
            loss = design.get('loss', float('inf'))
            metrics = design.get('metrics', {})

            self._write(f"Rank {rank}:")
            self._write(f"  Total Cost: {loss:.2f}")
            self._write(f"  Parameters: {params}")
            self._write(f"  Metrics:")
            
            # Print raw metrics
            for metric in ["Mechanical_Power_Loss", "CF_Case", "Max_Piston_Contact_Pressure", "is_successful"]:
                if metric in metrics:
                    raw_val = metrics[metric]
                    raw_str = f"{raw_val:.2f}" if isinstance(raw_val, (float, int)) else str(raw_val)
                    self._write(f"    - {metric}: {raw_str}")
            
            self._write("")

        self._write("Optimization Run Completed.")
