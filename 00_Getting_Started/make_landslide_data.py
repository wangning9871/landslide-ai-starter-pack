# -*- coding: utf-8 -*-
"""
make_landslide_data.py
AI Starter Pack for landslide modelling - data for the first example

You do NOT need to run this file: the two CSV files it makes are already in
the folder. It is here so you can see where the data come from.

Each row is one slope (one "site"). The AI model will see three inputs:
    Slope_deg     slope angle (degrees)
    Soil_depth_m  thickness of the soil layer above the bedrock (m)
    Rain_mm       rainfall in the last 24 hours (mm)
and must predict one output (the class):
    Landslide     1 = the slope failed, 0 = it did not fail

How the class is decided
The data are synthetic. Each site is checked with the infinite-slope model:
    FS = c / (gamma * z * sin(b) * cos(b)) + (1 - m * gamma_w / gamma) * tan(phi) / tan(b)
where b is the slope angle, z the soil depth and m the saturated fraction of
the soil layer (more rain and thinner soil -> wetter soil). FS < 1 means the
slope fails.
The soil strength (cohesion c and friction angle phi) changes from site to
site, but it is NOT given to the AI model. This hidden variability makes the
problem realistic: two sites with the same three inputs can behave
differently, so no model can be 100 % right.
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_SITES = 400
SEED = 2026
GAMMA = 19.0       # unit weight of the soil (kN/m3)
GAMMA_W = 9.81     # unit weight of water (kN/m3)

try:
    FOLDER = Path(__file__).resolve().parent
except NameError:
    FOLDER = Path.cwd()

rng = np.random.default_rng(SEED)


def factor_of_safety(slope_deg, depth_m, rain_mm, cohesion_kpa, phi_deg):
    """Infinite-slope factor of safety with a simple rain-saturation rule."""
    b = np.radians(slope_deg)
    phi = np.radians(phi_deg)
    m = np.minimum(1.0, rain_mm / (60.0 * depth_m))   # saturated fraction, 0 to 1
    cohesion_part = cohesion_kpa / (GAMMA * depth_m * np.sin(b) * np.cos(b))
    friction_part = (1.0 - m * GAMMA_W / GAMMA) * np.tan(phi) / np.tan(b)
    return cohesion_part + friction_part


# Training sites: inputs drawn at random inside realistic ranges
slope = rng.uniform(10, 50, N_SITES)
depth = rng.uniform(0.5, 3.0, N_SITES)
rain = rng.uniform(0, 200, N_SITES)

# Hidden soil strength (not saved in the CSV)
cohesion = rng.uniform(2, 8, N_SITES)
phi = rng.uniform(28, 36, N_SITES)

fs = factor_of_safety(slope, depth, rain, cohesion, phi)

sites = pd.DataFrame({
    "Slope_deg": slope.round(1),
    "Soil_depth_m": depth.round(2),
    "Rain_mm": rain.round(1),
    "Landslide": (fs < 1.0).astype(int),
})
sites.to_csv(FOLDER / "landslide_sites.csv", index=False)

# New sites to predict: inputs only, as in real life (we do not know the answer)
new_sites = pd.DataFrame({
    "Site_ID": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
    "Slope_deg": [15, 15, 35, 35, 35, 45, 28, 30],
    "Soil_depth_m": [1.0, 1.0, 1.0, 1.0, 2.5, 0.6, 1.5, 1.5],
    "Rain_mm": [20, 180, 10, 150, 60, 5, 100, 260],   # S8: more rain than any training site
})
new_sites.to_csv(FOLDER / "new_sites.csv", index=False)

print(f"Saved {len(sites)} training sites to landslide_sites.csv")
print("Sites per class:", sites["Landslide"].value_counts().sort_index().to_dict())
print(f"Saved {len(new_sites)} new sites to new_sites.csv")
