"""
generate_data.py
Synthetic soil-sample dataset for the Bunawan crop-suitability capstone.

!! Values are SIMULATED (not real BSWM / MAO soil reports). The barangay soil profiles
   below are ASSUMED to create realistic variation (lowland clay/flood-prone vs upland
   loam/well-drained). Replace with your real CSV via the sidebar uploader in app.py.

Run:  python generate_data.py   ->  creates bunawan_soil_data.csv (300 rows)
suitability_level is NOT stored in the CSV: the app computes it from the documented rules.
"""
import numpy as np
import pandas as pd

from rules import CROPS, DRAINAGE, NPK_LEVELS, TEXTURES, crop_matrix

# 10 barangays of Bunawan. Tuple = (mean pH, mean organic matter %, texture probs over TEXTURES,
#                                   drainage probs [Poor, Moderate, Good], P(flood-prone))
LOW = [0.35, 0.30, 0.20, 0.10, 0.05, 0.00]      # lowland: clay-heavy
MID = [0.08, 0.12, 0.25, 0.30, 0.20, 0.05]
UP = [0.00, 0.02, 0.18, 0.40, 0.30, 0.10]        # upland: loam / sandy loam
BARANGAYS = {
    "Alegria":       (5.9, 3.0, MID, [0.25, 0.40, 0.35], 0.35),
    "Bunawan Brook": (6.3, 3.4, UP,  [0.05, 0.30, 0.65], 0.15),
    "Consuelo":      (6.0, 3.1, MID, [0.20, 0.40, 0.40], 0.30),
    "Imelda":        (6.2, 3.3, UP,  [0.10, 0.35, 0.55], 0.20),
    "Libertad":      (5.7, 2.8, LOW, [0.40, 0.35, 0.25], 0.45),
    "Mambalili":     (5.5, 2.6, LOW, [0.50, 0.35, 0.15], 0.55),
    "Nueva Era":     (6.4, 3.6, UP,  [0.05, 0.25, 0.70], 0.10),
    "Poblacion":     (6.5, 3.2, UP,  [0.05, 0.25, 0.70], 0.08),
    "San Marcos":    (6.1, 3.0, MID, [0.15, 0.40, 0.45], 0.25),
    "San Teodoro":   (5.6, 2.7, LOW, [0.45, 0.35, 0.20], 0.50),
}


def generate_synthetic_data(n: int = 300, seed: int = 21, missing_rate: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(BARANGAYS)
    rows = []
    for b in rng.choice(names, size=n):
        ph_m, om_m, tex_p, dr_p, fl_p = BARANGAYS[b]
        ph = float(np.clip(rng.normal(ph_m, 0.55), 4.3, 8.0))
        om = float(np.clip(rng.lognormal(np.log(om_m), 0.35), 0.6, 8.0))
        rows.append({"barangay": b, "soil_ph": round(ph, 1), "organic_matter_percent": round(om, 1),
                     "soil_texture": rng.choice(TEXTURES, p=tex_p), "drainage": rng.choice(DRAINAGE, p=dr_p),
                     "flood_prone": "Yes" if rng.random() < fl_p else "No"})
    df = pd.DataFrame(rows)

    # N, P, K level: driven by organic matter + noise (Low / Medium / High)
    for col, offset in [("nitrogen_level", 0.0), ("phosphorus_level", -0.05), ("potassium_level", 0.05)]:
        v = df["organic_matter_percent"] / 5 + offset + rng.normal(0, 0.22, n)
        df[col] = np.select([v < 0.50, v < 0.78], ["Low", "Medium"], "High")

    # Crop grown: farmers mostly (65%) pick a crop that suits the soil, otherwise any crop
    pct = crop_matrix(df)[CROPS].values
    p = np.exp(pct / 8)
    p = p / p.sum(axis=1, keepdims=True)
    smart = np.array([rng.choice(CROPS, p=row) for row in p])
    df["crop_type"] = np.where(rng.random(n) < 0.65, smart, rng.choice(CROPS, size=n))

    df = df[["barangay", "soil_ph", "nitrogen_level", "phosphorus_level", "potassium_level",
             "organic_matter_percent", "soil_texture", "drainage", "flood_prone", "crop_type"]]
    # Inject a few random missing values (crop_type is never blank)
    for col in ["soil_ph", "nitrogen_level", "phosphorus_level", "potassium_level", "organic_matter_percent",
                "soil_texture", "drainage", "flood_prone"]:
        idx = rng.choice(n, size=max(1, int(n * missing_rate)), replace=False)
        df.loc[idx, col] = np.nan
    return df


if __name__ == "__main__":
    data = generate_synthetic_data()
    data.to_csv("bunawan_soil_data.csv", index=False)
    print(f"Saved bunawan_soil_data.csv  shape={data.shape}")
