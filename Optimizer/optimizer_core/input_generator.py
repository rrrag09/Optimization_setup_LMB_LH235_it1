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

def generate_profile(case, DC, lsp, output_path, l_KG=74.753):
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
    return output_path
