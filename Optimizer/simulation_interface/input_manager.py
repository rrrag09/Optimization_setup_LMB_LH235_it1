import os
import shutil
import re

def setup_simulation(sandbox_path, profile_filename, profile_source_path):
    """
    Sets up the input files for a simulation in the sandbox.
    
    1. Moves/Copies the generated profile to {sandbox_path}/inputs/{profile_filename}
    2. Edits {sandbox_path}/inputs/options_piston.txt to point to './input/{profile_filename}'
    """
    
    # 1. Place the profile file
    input_dir = os.path.join(sandbox_path, "input")
    os.makedirs(input_dir, exist_ok=True)
    
    dest_path = os.path.join(input_dir, profile_filename)
    shutil.copy2(profile_source_path, dest_path)
    
    # 2. Edit options_piston.txt
    options_file = os.path.join(input_dir, "options_piston.txt")
    
    if not os.path.exists(options_file):
        raise FileNotFoundError(f"options_piston.txt not found in {input_dir}. Template might be missing or corrupt.")
        
    with open(options_file, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
        
    new_lines = []
    # Regex to find the McrK_file line. 
    # Example line: McrK_file	./input/old_profile.txt
    # We want to replace the second part.
    
    for line in lines:
        if line.strip().startswith("McrK_file"):
            # Split by whitespace (tabs or spaces)
            parts = line.split()
            if len(parts) >= 2:
                # Reconstruct the line with a tab separator
                # parts[0] is 'McrK_file'
                new_line = f"{parts[0]}\t./input/{profile_filename}\n"
                new_lines.append(new_line)
            else:
                # If structure is unexpected, keep original
                new_lines.append(line)
        else:
            new_lines.append(line)
            
    with open(options_file, 'w') as f:
        f.writelines(new_lines)
        
    return True
