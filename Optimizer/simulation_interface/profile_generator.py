import os
import numpy as np

def calculate_composite_profile(delta_top, delta_bot, l_s_P, l_KG=75.753, num_points=500):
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

def generate_profile(lsp, DC, Case, output_path):
    """
    Generates the piston profile and saves it to output_path.
    
    Mapping:
    - lsp -> l_s_P
    - DC -> delta_bot (as per user implication in program_arch.md where DC is paired with bottom list)
    - Case -> delta_top (as per user implication)
    
    Args:
        lsp (float): Piston offset
        DC (int/float): Delta Bottom (microns)
        Case (int/float): Delta Top (microns)
        output_path (str): Full path to save the .txt file
    """
    # Assuming DC and Case are in microns, similar to delta_bot/delta_top logic in original script
    # The original script had lists: delta_top_list = (0, 4...), delta_bot_list = (0, 4...)
    # So we treat them as microns directly.
    
    delta_bot = float(DC)
    delta_top = float(Case)
    l_s_P = float(lsp)
    
    data = calculate_composite_profile(delta_top, delta_bot, l_s_P)
    
    save_profile_txt(data, output_path)
    return output_path