"""
rules.py - documented crop-suitability rules (single source of truth).

!! The ranges below are ASSUMED, general agronomic guidance used to build the
   labels. Confirm / replace them with DA-BSWM, PhilRice, PCA or MAO
   recommendations before using results for real decisions.

How a sample is scored for a crop (6 factors, 0-2 points each, max 12):
  pH, Texture, Drainage, Flooding, Fertility (N-P-K), Organic matter
  2 = optimal, 1 = acceptable, 0 = poor
Suitability level (score% = points / 12 x 100):
  Highly Suitable      score >= 80% and no factor at 0
  Moderately Suitable  score >= 60%
  Marginally Suitable  score >= 40%
  Not Suitable         score <  40%
Limiting-factor rules:
  * pH, drainage or flooding scoring 0 caps the level at Marginally Suitable
  * three or more factors scoring 0 -> Not Suitable
"""
import numpy as np
import pandas as pd

CROPS = ["Rice", "Corn", "Banana", "Coconut", "Vegetables", "Cacao"]
TEXTURES = ["Clay", "Silty Clay", "Clay Loam", "Loam", "Sandy Loam", "Sandy"]
DRAINAGE = ["Poor", "Moderate", "Good"]
NPK_LEVELS = ["Low", "Medium", "High"]
LEVELS = ["Highly Suitable", "Moderately Suitable", "Marginally Suitable", "Not Suitable"]
FACTOR_COLS = ["s_ph", "s_texture", "s_drainage", "s_flood", "s_fertility", "s_om"]
FACTOR_LABELS = {"s_ph": "pH", "s_texture": "Soil texture", "s_drainage": "Drainage", "s_flood": "Flooding",
                 "s_fertility": "Fertility (NPK)", "s_om": "Organic matter"}

# ph_opt / ph_tol = (min, max); flood = score if the plot is flood-prone (0-2);
# om = (optimal %, minimum acceptable %)
RULES = {
    "Rice": dict(ph_opt=(5.5, 7.0), ph_tol=(5.0, 7.5), tex_pref=["Clay", "Silty Clay"],
                 tex_ok=["Clay Loam", "Loam"], drain_pref=["Poor", "Moderate"], drain_ok=["Good"],
                 flood=1, om=(2.5, 1.5)),
    "Corn": dict(ph_opt=(5.8, 7.0), ph_tol=(5.5, 7.5), tex_pref=["Loam"],
                 tex_ok=["Clay Loam", "Sandy Loam"], drain_pref=["Good"], drain_ok=["Moderate"],
                 flood=0, om=(3.0, 2.0)),
    "Banana": dict(ph_opt=(5.5, 7.0), ph_tol=(5.0, 7.5), tex_pref=["Loam", "Clay Loam"],
                   tex_ok=["Sandy Loam", "Silty Clay"], drain_pref=["Good"], drain_ok=["Moderate"],
                   flood=0, om=(3.5, 2.5)),
    "Coconut": dict(ph_opt=(5.5, 7.0), ph_tol=(5.0, 8.0), tex_pref=["Sandy Loam", "Loam"],
                    tex_ok=["Clay Loam", "Sandy"], drain_pref=["Good", "Moderate"], drain_ok=[],
                    flood=1, om=(2.0, 1.0)),
    "Vegetables": dict(ph_opt=(6.0, 6.8), ph_tol=(5.5, 7.5), tex_pref=["Loam", "Sandy Loam"],
                       tex_ok=["Clay Loam"], drain_pref=["Good"], drain_ok=["Moderate"],
                       flood=0, om=(4.0, 3.0)),
    "Cacao": dict(ph_opt=(5.5, 7.0), ph_tol=(5.0, 7.5), tex_pref=["Loam", "Clay Loam"],
                  tex_ok=["Silty Clay", "Sandy Loam"], drain_pref=["Good"], drain_ok=["Moderate"],
                  flood=0, om=(3.5, 2.5)),
}


def rules_table() -> pd.DataFrame:
    """Human-readable table of the rules (shown in the app)."""
    rows = []
    for crop, r in RULES.items():
        rows.append({
            "Crop": crop,
            "pH optimal (2 pts)": f"{r['ph_opt'][0]} - {r['ph_opt'][1]}",
            "pH acceptable (1 pt)": f"{r['ph_tol'][0]} - {r['ph_tol'][1]}",
            "Texture optimal": ", ".join(r["tex_pref"]),
            "Texture acceptable": ", ".join(r["tex_ok"]) or "-",
            "Drainage optimal": ", ".join(r["drain_pref"]),
            "Drainage acceptable": ", ".join(r["drain_ok"]) or "-",
            "If flood-prone": {0: "0 pts (limiting)", 1: "1 pt (tolerates short flooding)", 2: "2 pts"}[r["flood"]],
            "Organic matter % (optimal / minimum)": f"{r['om'][0]} / {r['om'][1]}"})
    return pd.DataFrame(rows)


def score_frame(df: pd.DataFrame, crop=None) -> pd.DataFrame:
    """Score every row of `df` for a crop.
    crop=None -> use df['crop_type']; crop='Rice' -> score all rows for rice; or pass a Series."""
    if crop is None:
        cs = df["crop_type"]
    elif isinstance(crop, str):
        cs = pd.Series(crop, index=df.index)
    else:
        cs = crop
    out = pd.DataFrame(0, index=df.index, columns=FACTOR_COLS, dtype=int)
    lvl = {"Low": 0, "Medium": 1, "High": 2}
    fert_idx = pd.concat([df[c].map(lvl) for c in
                          ["nitrogen_level", "phosphorus_level", "potassium_level"]], axis=1).mean(axis=1)
    fert = np.where(fert_idx >= 1.5, 2, np.where(fert_idx >= 0.75, 1, 0))
    for name, r in RULES.items():
        m = (cs == name).values
        if not m.any():
            continue
        ph = df["soil_ph"].values
        out.loc[m, "s_ph"] = np.where((ph[m] >= r["ph_opt"][0]) & (ph[m] <= r["ph_opt"][1]), 2,
                                      np.where((ph[m] >= r["ph_tol"][0]) & (ph[m] <= r["ph_tol"][1]), 1, 0))
        tex = df["soil_texture"].values[m]
        out.loc[m, "s_texture"] = [2 if t in r["tex_pref"] else 1 if t in r["tex_ok"] else 0 for t in tex]
        dr = df["drainage"].values[m]
        out.loc[m, "s_drainage"] = [2 if d in r["drain_pref"] else 1 if d in r["drain_ok"] else 0 for d in dr]
        fl = df["flood_prone"].values[m]
        out.loc[m, "s_flood"] = np.where(fl == "Yes", r["flood"], 2)
        out.loc[m, "s_fertility"] = fert[m]
        om = df["organic_matter_percent"].values[m]
        out.loc[m, "s_om"] = np.where(om >= r["om"][0], 2, np.where(om >= r["om"][1], 1, 0))

    total = out[FACTOR_COLS].sum(axis=1)
    pct = total / 12 * 100
    zeros = (out[FACTOR_COLS] == 0).sum(axis=1)
    critical = (out["s_ph"] == 0) | (out["s_drainage"] == 0) | (out["s_flood"] == 0)
    rank = np.select([(pct >= 80) & (zeros == 0), pct >= 60, pct >= 40], [0, 1, 2], 3)
    rank = np.where(critical, np.maximum(rank, 2), rank)          # limiting factor -> at most Marginal
    rank = np.where(zeros >= 3, 3, rank)                           # 3+ failed factors -> Not Suitable
    out["total_score"] = total
    out["suitability_pct"] = pct.round(1)
    out["suitability_level"] = np.array(LEVELS)[rank]
    return out


def crop_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Suitability % of every sample for every crop (rows = samples, columns = crops)."""
    return pd.DataFrame({c: score_frame(df, c)["suitability_pct"] for c in CROPS})


def improvement_actions(soil: dict, scores: dict, crop: str) -> list:
    """Plain-language soil improvement suggestions for ONE sample and crop.
    General guidance only - confirm with a soil test and MAO / BSWM / PhilRice recommendations."""
    r = RULES[crop]
    acts = []
    ph = soil["soil_ph"]
    if scores["s_ph"] < 2:
        if ph < r["ph_opt"][0]:
            acts.append(f"Soil is too acidic (pH {ph:.1f}; target {r['ph_opt'][0]}-{r['ph_opt'][1]}): apply agricultural "
                        "lime based on a soil-test recommendation and add organic matter.")
        else:
            acts.append(f"Soil is too alkaline (pH {ph:.1f}; target {r['ph_opt'][0]}-{r['ph_opt'][1]}): add organic "
                        "matter and use acid-forming fertilizers; avoid liming.")
    if scores["s_texture"] < 2:
        if soil["soil_texture"] in ("Sandy", "Sandy Loam"):
            acts.append(f"{soil['soil_texture']} drains fast and holds few nutrients: add compost, mulch and split "
                        "fertilizer applications.")
        else:
            acts.append(f"{soil['soil_texture']} is not ideal for {crop.lower()}: improve structure with compost and "
                        f"rice hull/organic residues, or consider a crop better matched to the soil.")
    if scores["s_drainage"] < 2:
        if crop == "Rice":
            acts.append("Good drainage can drain paddies too fast: strengthen bunds and puddle fields to hold water.")
        else:
            acts.append(f"{soil['drainage']} drainage: dig drainage canals, use raised beds or ridges, avoid waterlogging.")
    if scores["s_flood"] < 2 and soil["flood_prone"] == "Yes":
        acts.append("Flood-prone plot: use flood-tolerant or short-duration varieties, adjust the planting calendar, "
                    "and coordinate with MDRRMO flood advisories; consider a more flood-tolerant crop.")
    if scores["s_fertility"] < 2:
        low = [n for n, c in [("nitrogen", "nitrogen_level"), ("phosphorus", "phosphorus_level"),
                              ("potassium", "potassium_level")] if soil[c] == "Low"]
        acts.append("Raise soil fertility" + (f" (low {', '.join(low)})" if low else "") +
                    ": apply fertilizer according to soil-test recommendations and add compost or manure.")
    if scores["s_om"] < 2:
        acts.append(f"Organic matter is {soil['organic_matter_percent']:.1f}% (target >= {r['om'][0]}%): incorporate "
                    "compost, manure, crop residues or green-manure legumes.")
    if not acts:
        acts.append("Soil conditions are already optimal for this crop: maintain current practices and monitor yearly.")
    return acts
