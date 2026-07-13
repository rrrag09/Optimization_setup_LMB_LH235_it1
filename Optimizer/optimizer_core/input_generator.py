import numpy as np
import os

def calculate_composite_profile(delta_top, delta_bot, l_s_P, l_KG, num_points=500):
    """
    Calculates a composite barrel profile.
    """
    midpoint = l_KG / 2.0
    peak_x = midpoint + l_s_P

    d_crown = np.abs(l_KG - peak_x)
    d_skirt = np.abs(0.0 - peak_x)

    # --- Top Arc ---
    if delta_top > 1e-9:
        R_top = (d_crown**2 + delta_top**2) / (2 * delta_top)
    else:
        R_top = np.inf

    # --- Bottom Arc ---
    if delta_bot > 1e-9:
        R_bot = (d_skirt**2 + delta_bot**2) / (2 * delta_bot)
    else:
        R_bot = np.inf

    x = np.linspace(0.0, l_KG, num_points)
    y = np.zeros_like(x)

    for i, xi in enumerate(x):
        d = np.abs(xi - peak_x)
        if xi >= peak_x:
            if np.isinf(R_top):
                y[i] = 0.0
            else:
                y[i] = -(R_top - np.sqrt(R_top**2 - d**2))
        else:
            if np.isinf(R_bot):
                y[i] = 0.0
            else:
                y[i] = -(R_bot - np.sqrt(R_bot**2 - d**2))

    return {"x": x, "y": y}

def save_profile_txt(data, filepath):
    """
    Saves the profile data to a tab-delimited text file.
    """
    x = data['x']
    y = data['y']
    np.savetxt(filepath, np.column_stack([x, y]), fmt="%.6f", delimiter="\t")

def generate_profile(case, DC, lsp, output_path, l_KG=62.5):
    """
    case: delta_top (microns)
    DC: delta_bot (microns)
    lsp: l_s_P (mm)
    """
    # Assuming DC and case are already properly handled and passed as floats
    delta_top = float(case)
    delta_bot = float(DC)
    l_s_P = float(lsp)
    
    data = calculate_composite_profile(delta_top, delta_bot, l_s_P, l_KG)
    save_profile_txt(data, output_path)

def update_geometry_clearance(input_dir: str, clearance: float):
    """
    Reads geometry.txt, finds dK, computes dZ = dK + clearance, 
    and writes back the updated dZ to geometry.txt.
    """
    geom_path = os.path.join(input_dir, "geometry.txt")
    if not os.path.exists(geom_path):
        return False, f"geometry.txt not found at {geom_path}"
    
    try:
        with open(geom_path, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
            
        dk_val = 29.436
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
                
        with open(geom_path, 'w', encoding='utf-8-sig') as f:
            f.writelines(lines)
            
        return True, ""
    except Exception as e:
        return False, str(e)
