import os
import re
import math
import numpy as np
import shutil

class DataExtractor:
    def __init__(self):
        self.piston_txt_metrics = [
            "Mechanical_Power_Loss",
            "F_Contact_3", 
            "F_Contact_4" 
        ]
        
        self.matlab_files = {
            "Piston_Contact_Pressure.txt": 0.00001,       # MPa/Pa -> Bar
        }

    def extract_metrics(self, run_dir):
        results = {
            "Mechanical_Power_Loss": None,
            "CF_Case": None,
            "Max_Piston_Contact_Pressure": None,
        }

        output_dir = os.path.join(run_dir, "output", "piston")
        piston_txt = os.path.join(output_dir, "piston.txt")
        matlab_dir = os.path.join(output_dir, "matlab")

        # 1. Parse piston.txt
        if os.path.exists(piston_txt):
            piston_data = self._parse_piston_txt(piston_txt)
            results.update(piston_data)

        # 2. Parse Matlab files
        if os.path.exists(matlab_dir):
            contact_pressure_file = os.path.join(matlab_dir, "Piston_Contact_Pressure.txt")

            val, _ = self._parse_matlab_txt_fast(contact_pressure_file, self.matlab_files["Piston_Contact_Pressure.txt"])
            if val is not None:
                results["Max_Piston_Contact_Pressure"] = val

        # 3. Extract Target Revolutions
        target_revs = 5 # Default
        lubrication_file = os.path.join(run_dir, "input", "lubrication_module.txt")
        if os.path.exists(lubrication_file):
            try:
                with open(lubrication_file, "r") as f:
                    for line in f:
                        if line.strip().startswith("n_lubrication_revolutions"):
                            parts = line.split()
                            if len(parts) >= 2:
                                target_revs = int(parts[1])
            except Exception as e:
                pass
        results["Target_Revolutions"] = target_revs

        # 4. Extract Completed Revolutions from piston_log.txt
        completed_revs = 0
        piston_log_file = os.path.join(run_dir, "piston_log.txt")
        if os.path.exists(piston_log_file):
            try:
                with open(piston_log_file, "r") as f:
                    content = f.read()
                    matches = re.findall(r'REVOLUTION:\s*(\d+)', content)
                    if matches:
                        completed_revs = int(matches[-1])
            except Exception as e:
                pass
        results["Completed_Revolutions"] = completed_revs

        # 5. Check piston.txt row count
        row_count = 0
        if os.path.exists(piston_txt):
            try:
                with open(piston_txt, "r") as f:
                    row_count = sum(1 for line in f if line.strip()) - 1
            except Exception:
                pass
        results["Piston_Txt_Row_Count"] = row_count

        # --- Cleanup Logic ---
        # Remove everything in matlab/ that we are NOT explicitly
        # reading.  ``self.matlab_files`` is the whitelist -- only the
        # files listed there are kept.  In particular, the
        # Piston_Gap_Pressure.txt file produced by the simulation is
        # no longer used by the optimizer and is therefore deleted
        # here.  This is intentional: it keeps the per-trial
        # output/piston/matlab/ directory small and prevents stale
        # gap-pressure data from being inspected by mistake.
        try:
            vtk_dir = os.path.join(output_dir, "vtk")
            if os.path.exists(vtk_dir):
                shutil.rmtree(vtk_dir, ignore_errors=True)

            if os.path.exists(matlab_dir):
                needed_files = set(self.matlab_files.keys())
                for item in os.listdir(matlab_dir):
                    if item in needed_files:
                        continue
                    item_path = os.path.join(matlab_dir, item)
                    try:
                        if os.path.isfile(item_path):
                            os.remove(item_path)
                        elif os.path.isdir(item_path):
                            shutil.rmtree(item_path, ignore_errors=True)
                    except OSError:
                        pass
        except OSError:
            pass

        return results

    def _parse_piston_txt(self, filepath):
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            
            if not lines: return {}
            
            header = lines[0].strip().split('\t')
            col_map = {name: i for i, name in enumerate(header)}
            
            mech_loss_idx = col_map.get("Mechanical_Power_Loss")
            f3_idx = col_map.get("F_Contact_3")
            f4_idx = col_map.get("F_Contact_4")
            rev_idx = col_map.get("revolution")
            
            if rev_idx is None:
                if len(header) > 1: rev_idx = 1
                else: return {}

            data_rows = []
            rev_vals = []
            
            for line in lines[1:]:
                parts = line.strip().split('\t')
                if len(parts) <= rev_idx: continue
                try:
                    r_val = float(parts[rev_idx])
                    rev_vals.append(r_val)
                    data_rows.append((r_val, parts))
                except ValueError:
                    continue
            
            if not rev_vals: return {}
            
            max_rev = max(rev_vals)
            cutoff = max_rev - 1.0 # Last revolution
            
            mech_loss_sum = 0.0
            cf_case_sum = 0.0
            count = 0
            
            for r_val, parts in data_rows:
                if r_val >= cutoff:
                    count += 1
                    if mech_loss_idx is not None:
                         try: mech_loss_sum += float(parts[mech_loss_idx])
                         except: pass
                    if f3_idx is not None and f4_idx is not None:
                        try:
                            v3 = float(parts[f3_idx])
                            v4 = float(parts[f4_idx])
                            cf_case_sum += math.sqrt(v3*v3 + v4*v4)
                        except: pass
            
            metrics = {}
            if count > 0:
                if mech_loss_idx is not None:
                    metrics["Mechanical_Power_Loss"] = mech_loss_sum / count
                if f3_idx is not None and f4_idx is not None:
                    metrics["CF_Case"] = cf_case_sum / count
            
            return metrics
        except Exception:
            return {}

    def _parse_matlab_txt_fast(self, filepath, conversion_factor):
        if not os.path.exists(filepath):
            return None, None
        
        READ_SIZE = 20 * 1024 * 1024 
        
        try:
            filesize = os.path.getsize(filepath)
            with open(filepath, 'rb') as f:
                if filesize > READ_SIZE:
                    f.seek(-READ_SIZE, os.SEEK_END)
                    raw_data = f.read()
                    text_data = raw_data.decode('utf-8', errors='ignore')
                else:
                    text_data = f.read().decode('utf-8', errors='ignore')

            chunks = text_data.split('%')
            max_vals = []
            mean_vals = []
            count = 0
            
            for chunk in reversed(chunks):
                stripped_chunk = chunk.strip()
                if not stripped_chunk: continue
                if not (stripped_chunk.startswith('PHI') or stripped_chunk.startswith('Revolution')): continue
                    
                first_newline = stripped_chunk.find('\n')
                if first_newline == -1: continue
                
                numbers_str = stripped_chunk[first_newline+1:]
                
                try:
                    matrix = np.fromstring(numbers_str, sep=' ')
                    if matrix.size == 0: continue
                    
                    matrix = matrix * conversion_factor
                    max_vals.append(np.nanmax(matrix))
                    mean_vals.append(np.nanmean(matrix))
                    
                    count += 1
                    if count >= 360:
                        break
                except ValueError:
                    continue

            if count == 0:
                return None, None
            
            return np.mean(max_vals), np.mean(mean_vals)
        except Exception:
            return None, None
