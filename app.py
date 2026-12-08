"""
app.py - Soil-Based Crop Suitability Classification Using Decision Tree Algorithm with an
Interactive Decision Support Dashboard for Crop Planning in Bunawan, Agusan del Sur
(Streamlit + Plotly)

Run:  streamlit run app.py
"""
import html as htmllib
import io
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import rules as R
from generate_data import generate_synthetic_data

st.set_page_config(page_title="Bunawan Crop Suitability DSS", page_icon="🌱", layout="wide")

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
DATA_FILE = Path(__file__).with_name("bunawan_soil_data.csv")
REQUIRED = ["barangay", "soil_ph", "nitrogen_level", "phosphorus_level", "potassium_level",
            "organic_matter_percent", "soil_texture", "drainage", "flood_prone", "crop_type"]
NUM_COLS = ["soil_ph", "organic_matter_percent"]
LEVEL_COLS = ["nitrogen_level", "phosphorus_level", "potassium_level"]
TEXT_COLS = ["barangay", "soil_texture", "drainage", "flood_prone", "crop_type"]
NA_VALUES = ["", "NA", "N/A", "NaN", "nan", "NULL", "null"]
LEVEL_COLORS = {"Highly Suitable": "#2e9e5b", "Moderately Suitable": "#9bc53d",
                "Marginally Suitable": "#f0a202", "Not Suitable": "#d1495b"}
POOR_LEVELS = ["Marginally Suitable", "Not Suitable"]

# Model features: soil properties + crop (the suitability label is derived from these via the rules)
F_NUM = ["soil_ph", "organic_matter_percent"]
F_ORD = ["nitrogen_level", "phosphorus_level", "potassium_level", "drainage"]
F_CAT = ["crop_type", "soil_texture", "flood_prone"]
FEATURES = F_NUM + F_ORD + F_CAT
CAT_PREFIXES = ["crop_type_", "soil_texture_", "flood_prone_"]
ORD_LABELS = {"nitrogen_level": R.NPK_LEVELS, "phosphorus_level": R.NPK_LEVELS,
              "potassium_level": R.NPK_LEVELS, "drainage": R.DRAINAGE}
PRETTY = {"soil_ph": "soil pH", "organic_matter_percent": "organic matter %", "nitrogen_level": "nitrogen",
          "phosphorus_level": "phosphorus", "potassium_level": "potassium", "drainage": "drainage",
          "crop_type": "crop", "soil_texture": "soil texture", "flood_prone": "flood-prone",
          "s_ph": "pH match score", "s_texture": "texture match score", "s_drainage": "drainage match score",
          "s_flood": "flooding score", "s_fertility": "fertility score", "s_om": "organic matter score"}


# ----------------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------------
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# DATA LOADING & PREPROCESSING
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes: Optional[bytes]) -> pd.DataFrame:
    """Uploaded CSV > local CSV > freshly generated synthetic data."""
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes), keep_default_na=False, na_values=NA_VALUES)
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE, keep_default_na=False, na_values=NA_VALUES)
    return generate_synthetic_data()


def _to_level(s: pd.Series) -> pd.Series:
    """N/P/K -> Low/Medium/High. Numeric columns are split into terciles."""
    num = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() > 0 and num.notna().sum() >= 0.8 * s.notna().sum():
        return pd.qcut(num.rank(method="first"), 3, labels=R.NPK_LEVELS).astype(object)
    m = {"low": "Low", "l": "Low", "medium": "Medium", "med": "Medium", "m": "Medium", "moderate": "Medium",
         "high": "High", "h": "High"}
    return s.map(lambda v: m.get(str(v).strip().lower(), np.nan) if pd.notna(v) else np.nan)


def clean_text(raw: pd.DataFrame) -> pd.DataFrame:
    """Types, spelling/case, impossible values -> NaN (no imputation yet)."""
    df = raw[REQUIRED].copy()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["soil_ph"].between(2, 12), "soil_ph"] = np.nan
    df.loc[~df["organic_matter_percent"].between(0, 30), "organic_matter_percent"] = np.nan
    for c in LEVEL_COLS:
        df[c] = _to_level(df[c])
    for c in TEXT_COLS:
        df[c] = df[c].map(lambda v: re.sub(r"[_\-]+", " ", str(v)).strip().title()
                          if pd.notna(v) and str(v).strip() != "" else np.nan)
    df["flood_prone"] = df["flood_prone"].map({"Yes": "Yes", "Y": "Yes", "True": "Yes", "1": "Yes",
                                               "No": "No", "N": "No", "False": "No", "0": "No"})
    return df


def quality_notes(raw: pd.DataFrame) -> list:
    """Warnings about values the rules do not recognise."""
    d = clean_text(raw)
    notes = []
    bad_crop = d["crop_type"].notna() & ~d["crop_type"].isin(R.CROPS) | d["crop_type"].isna()
    if bad_crop.any():
        notes.append(f"{int(bad_crop.sum())} row(s) dropped: crop_type missing or not one of {', '.join(R.CROPS)}.")
    for col, allowed in [("soil_texture", R.TEXTURES), ("drainage", R.DRAINAGE)]:
        odd = sorted(set(d[col].dropna()) - set(allowed))
        if odd:
            notes.append(f"Unrecognised {col} value(s): {', '.join(odd)} - scored as 0 by the rules. "
                         f"Expected: {', '.join(allowed)}.")
    return notes


def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    m = clean_text(raw).isna().sum().astype(int).rename("missing").to_frame()
    m["percent"] = (m["missing"] / len(raw) * 100).round(2)
    return m.reset_index().rename(columns={"index": "column"})


def _fill_mode(df: pd.DataFrame, col: str, default: str) -> pd.Series:
    """Fill gaps with the most frequent value of the same barangay, then of all rows."""
    by_b = df.groupby("barangay")[col].transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    overall = df[col].mode().iloc[0] if df[col].notna().any() else default
    return df[col].fillna(by_b).fillna(overall)


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean, impute, then apply the documented rules to create suitability_level."""
    df = clean_text(raw)
    df = df[df["crop_type"].isin(R.CROPS)].copy()          # crop is required for the rules
    df["barangay"] = df["barangay"].fillna("Unknown")
    for c in NUM_COLS:                                      # median of barangay, then overall median
        df[c] = df[c].fillna(df.groupby("barangay")[c].transform("median")).fillna(df[c].median())
    for c, d in [("soil_texture", "Loam"), ("drainage", "Moderate"), ("flood_prone", "No"),
                 ("nitrogen_level", "Medium"), ("phosphorus_level", "Medium"), ("potassium_level", "Medium")]:
        df[c] = _fill_mode(df, c, d)
    df = df.reset_index(drop=True)
    df = df.join(R.score_frame(df))                         # factor scores, total, %, level
    df.insert(0, "sample_no", np.arange(1, len(df) + 1))
    return df


# ----------------------------------------------------------------------------
# DATA MINING: CLASSIFICATION (Decision Tree primary, Random Forest for comparison)
# ----------------------------------------------------------------------------
def make_pre(eng: bool = False):
    """eng=True adds the six crop-matching factor scores (0-2) as extra inputs."""
    parts = [("num", "passthrough", F_NUM),
             ("ord", OrdinalEncoder(categories=[ORD_LABELS[c] for c in F_ORD], handle_unknown="use_encoded_value",
                                    unknown_value=-1), F_ORD),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), F_CAT)]
    if eng:
        parts.append(("eng", "passthrough", R.FACTOR_COLS))
    return ColumnTransformer(parts)


@st.cache_data(show_spinner="Training Decision Tree and Random Forest...")
def train_models(df: pd.DataFrame, depth: int, eng: bool) -> dict:
    feats = FEATURES + (R.FACTOR_COLS if eng else [])
    X, y = df[feats], df["suitability_level"]
    vc = y.value_counts()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42,
                                              stratify=y if vc.min() >= 2 else None)
    models = {"Decision Tree": DecisionTreeClassifier(max_depth=depth, random_state=42),
              "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)}
    n_splits = min(5, int(vc.min()))
    out = {"metrics": [], "cm": {}, "importance": {}, "split": (len(X_tr), len(X_te)), "pipes": {},
           "features": feats}
    for name, clf in models.items():
        pipe = Pipeline([("pre", make_pre(eng)), ("clf", clf)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        row = {"Model": name, "Accuracy": accuracy_score(y_te, pred),
               "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
               "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
               "F1-score": f1_score(y_te, pred, average="weighted", zero_division=0)}
        if n_splits >= 2:                                   # cross-validated accuracy for a fairer comparison
            cv = cross_val_score(Pipeline([("pre", make_pre(eng)), ("clf", clf)]), X, y,
                                 cv=StratifiedKFold(n_splits, shuffle=True, random_state=42))
            row["CV accuracy (mean)"], row["CV accuracy (std)"] = cv.mean(), cv.std()
        out["metrics"].append(row)
        out["cm"][name] = confusion_matrix(y_te, pred, labels=R.LEVELS)

        names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
        agg = {}
        for n, v in imp.items():                            # sum one-hot columns back to the original feature
            base = next((p[:-1] for p in CAT_PREFIXES if n.startswith(p)), n)
            agg[base] = agg.get(base, 0) + v
        out["importance"][name] = (pd.Series(agg).sort_values(ascending=False).rename("importance")
                                   .reset_index().rename(columns={"index": "feature"}))
        out["pipes"][name] = pipe
        if name == "Decision Tree":
            out["names"] = names
            out["rules"] = export_text(pipe.named_steps["clf"], feature_names=names, decimals=2)
    out["metrics"] = pd.DataFrame(out["metrics"]).round(3)
    return out


def tree_figure(pipe, names, depth_show: int) -> Figure:
    clf = pipe.named_steps["clf"]
    fig = Figure(figsize=(26, 10), dpi=70)
    FigureCanvasAgg(fig)          # plot_tree needs a rendering canvas (a bare Figure raises AttributeError)
    ax = fig.subplots()
    plot_tree(clf, feature_names=names, class_names=list(clf.classes_), filled=True, rounded=True,
              fontsize=9, max_depth=depth_show, impurity=False, ax=ax)
    return fig


def _cond_text(name: str, thr: float, went_left: bool) -> str:
    """Turn one tree test into plain language."""
    if name in ORD_LABELS:
        labels = [l for i, l in enumerate(ORD_LABELS[name]) if (i <= thr) == went_left]
        return f"{PRETTY[name]} is {' or '.join(labels)}"
    for p in CAT_PREFIXES:
        if name.startswith(p):
            col, val = p[:-1], name[len(p):]
            return f"{PRETTY[col]} {'is not' if went_left else 'is'} {val}"
    return f"{PRETTY.get(name, name)} {'<=' if went_left else '>'} {thr:.2f}"


def matched_rule(pipe, names, one: pd.DataFrame, feats: list) -> list:
    """The Decision Tree path (as readable conditions) that a single record follows."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    X = pre.transform(one[feats])
    conds = []
    for node in clf.decision_path(X).indices:
        t = clf.tree_
        if t.children_left[node] == t.children_right[node]:
            continue                                        # leaf
        f, thr = t.feature[node], t.threshold[node]
        conds.append(_cond_text(names[f], thr, bool(X[0, f] <= thr)))
    return conds


# ----------------------------------------------------------------------------
# DATA MINING: CLUSTERING (soil properties)
# ----------------------------------------------------------------------------
def describe_cluster(r) -> str:
    ph = "Acidic" if r["avg_ph"] < 5.5 else ("Near-neutral" if r["avg_ph"] <= 7.0 else "Alkaline")
    om = "low" if r["avg_om"] < 2 else ("moderate" if r["avg_om"] < 3.5 else "good")
    fert = "low" if r["fertility_index"] < 0.67 else ("medium" if r["fertility_index"] < 1.33 else "high")
    dr = "mostly poorly drained" if r["drainage_index"] < 0.67 else (
        "moderately drained" if r["drainage_index"] < 1.33 else "well drained")
    fl = "often flood-prone" if r["pct_flood"] >= 50 else ("sometimes flood-prone" if r["pct_flood"] >= 25
                                                           else "rarely flood-prone")
    return (f"{ph} soil (pH {r['avg_ph']:.1f}), {om} organic matter ({r['avg_om']:.1f}%), {fert} fertility, "
            f"mostly {r['top_texture']}, {dr}, {fl}.")


@st.cache_data(show_spinner="Clustering soil properties...")
def run_kmeans(df: pd.DataFrame) -> dict:
    lv = {"Low": 0, "Medium": 1, "High": 2}
    X = pd.DataFrame({"ph": df["soil_ph"], "om": df["organic_matter_percent"],
                      "n": df["nitrogen_level"].map(lv), "p": df["phosphorus_level"].map(lv),
                      "k": df["potassium_level"].map(lv),
                      "drain": df["drainage"].map({"Poor": 0, "Moderate": 1, "Good": 2}).fillna(1),
                      "flood": (df["flood_prone"] == "Yes").astype(float)})
    X = X.join(pd.get_dummies(df["soil_texture"], prefix="tex").astype(float))
    Xs = StandardScaler().fit_transform(X)                  # scaling is required for K-Means
    ks = list(range(2, 9))
    inertia, sil = [], []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertia.append(m.inertia_)
        sil.append(silhouette_score(Xs, m.labels_))
    best_k = ks[int(np.argmax(sil))]                         # highest Silhouette Score
    d = df.copy()
    d["cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Xs)
    d["fert_idx"] = X[["n", "p", "k"]].mean(axis=1).values
    d["drain_idx"] = X["drain"].values
    cm = R.crop_matrix(d)
    cm["cluster"] = d["cluster"].values
    best_crop = cm.groupby("cluster").mean().idxmax(axis=1)
    prof = (d.groupby("cluster")
            .agg(samples=("barangay", "size"), avg_ph=("soil_ph", "mean"), avg_om=("organic_matter_percent", "mean"),
                 fertility_index=("fert_idx", "mean"), drainage_index=("drain_idx", "mean"),
                 pct_flood=("flood_prone", lambda s: (s == "Yes").mean() * 100),
                 top_texture=("soil_texture", lambda s: s.mode().iloc[0]),
                 avg_suitability_pct=("suitability_pct", "mean")).reset_index())
    prof["best_crop_by_rules"] = prof["cluster"].map(best_crop)
    prof["plain_language_profile"] = prof.apply(describe_cluster, axis=1)
    prof["cluster"] = "Cluster " + prof["cluster"].astype(str)
    return {"ks": ks, "inertia": inertia, "sil": sil, "best_k": best_k, "prof": prof.round(2)}


# ----------------------------------------------------------------------------
# DECISION SUPPORT
# ----------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


def barangay_summary(df: pd.DataFrame, poor_cut: float) -> pd.DataFrame:
    d = df.assign(high=(df["suitability_level"] == "Highly Suitable").astype(int),
                  poor=df["suitability_level"].isin(POOR_LEVELS).astype(int),
                  flood=(df["flood_prone"] == "Yes").astype(int))
    s = d.groupby("barangay").agg(samples=("barangay", "size"), avg_suitability_pct=("suitability_pct", "mean"),
                                  pct_highly=("high", "mean"), pct_poor=("poor", "mean"),
                                  pct_flood_prone=("flood", "mean"), avg_ph=("soil_ph", "mean"),
                                  avg_om=("organic_matter_percent", "mean")).reset_index()
    for c in ["pct_highly", "pct_poor", "pct_flood_prone"]:
        s[c] *= 100
    s["priority_index"] = 100 * (0.5 * _norm(s["pct_poor"]) + 0.3 * _norm(100 - s["avg_suitability_pct"])
                                 + 0.2 * _norm(s["pct_flood_prone"]))
    s["priority_area"] = s["pct_poor"] >= poor_cut
    cmean = crop_by_barangay(df)
    s["recommended_crops"] = s["barangay"].map(
        lambda b: ", ".join(f"{c} ({v:.0f}%)" for c, v in cmean.loc[b].sort_values(ascending=False).head(3).items()))
    s = s.sort_values("priority_index", ascending=False).reset_index(drop=True)
    s.insert(0, "rank", s.index + 1)
    return s


def crop_by_barangay(df: pd.DataFrame) -> pd.DataFrame:
    """Average suitability % of every crop for the soil samples of each barangay."""
    cm = R.crop_matrix(df)
    cm["barangay"] = df["barangay"].values
    return cm.groupby("barangay").mean()


def barangay_actions(df: pd.DataFrame, barangay: str) -> str:
    """Most common soil limitations of the crops currently grown in a barangay -> improvement actions."""
    b = df[df["barangay"] == barangay]
    rates = {f: (b[f] < 2).mean() for f in R.FACTOR_COLS}
    top = [f for f, v in sorted(rates.items(), key=lambda kv: -kv[1]) if v >= 0.30][:2]
    text = {"s_ph": ("Lime acidic soils based on soil tests" if b["soil_ph"].mean() < 6.0
                     else "Manage alkaline soils with organic matter"),
            "s_texture": "Improve soil structure with compost and match crops to soil texture",
            "s_drainage": "Build drainage canals / raised beds (or grow rice on poorly drained plots)",
            "s_flood": "Use flood-tolerant varieties, adjust planting calendar, coordinate with MDRRMO",
            "s_fertility": "Apply soil-test-based fertilizer plus compost or manure",
            "s_om": "Add compost, manure, crop residues or green manure"}
    acts = [f"{R.FACTOR_LABELS[f]} ({rates[f] * 100:.0f}% of samples limited): {text[f]}" for f in top]
    return " | ".join(acts) if acts else "Soil conditions are generally adequate: maintain and monitor"


# ----------------------------------------------------------------------------
# REPORT BUILDERS (Markdown + HTML)
# ----------------------------------------------------------------------------
def render_md(sections) -> str:
    out = []
    for kind, content in sections:
        if kind == "h1":
            out.append(f"# {content}\n")
        elif kind == "h2":
            out.append(f"\n## {content}\n")
        elif kind == "p":
            out.append(content + "\n")
        elif kind == "bullets":
            out += [f"- {b}" for b in content] + [""]
        elif kind == "table":
            out.append(df_to_md(content) + "\n")
    return "\n".join(out)


def render_html(sections) -> str:
    parts = ["<html><head><meta charset='utf-8'><title>Crop Suitability Report</title><style>"
             "body{font-family:Arial,sans-serif;max-width:960px;margin:2em auto;padding:0 1em;color:#222}"
             "table{border-collapse:collapse;width:100%;margin:1em 0;font-size:13px}"
             "th,td{border:1px solid #ccc;padding:5px 8px;text-align:left}th{background:#eef3ee}"
             "h1{color:#2e6b3a}h2{border-bottom:2px solid #cde0cf;padding-bottom:4px}</style></head><body>"]
    for kind, content in sections:
        if kind in ("h1", "h2"):
            parts.append(f"<{kind}>{htmllib.escape(content)}</{kind}>")
        elif kind == "p":
            parts.append(f"<p>{htmllib.escape(content)}</p>")
        elif kind == "bullets":
            parts.append("<ul>" + "".join(f"<li>{htmllib.escape(b)}</li>" for b in content) + "</ul>")
        elif kind == "table":
            parts.append(content.to_html(index=False, border=0, escape=True))
    parts.append("</body></html>")
    return "".join(parts)


# ----------------------------------------------------------------------------
# SIDEBAR: DATA SOURCE, SETTINGS, FILTERS
# ----------------------------------------------------------------------------
st.sidebar.title("🌱 Crop Suitability DSS")
upload = st.sidebar.file_uploader("Upload your real CSV (optional)", type="csv")
st.sidebar.caption("Required columns: " + ", ".join(REQUIRED))

raw = load_data(upload.getvalue() if upload else None)
bad = [c for c in REQUIRED if c not in raw.columns]
if bad:
    st.error(f"Your CSV is missing required columns: {bad}")
    st.stop()
if upload is None:
    st.sidebar.info("Using SYNTHETIC demo data (not real soil reports).")
for note in quality_notes(raw):
    st.sidebar.warning(note)

df = preprocess(raw[REQUIRED])
vc = df["suitability_level"].value_counts()
if len(df) < 40 or len(vc) < 2 or vc.min() < 3:
    st.error("Not enough data for modelling: need at least 40 rows, 2+ suitability levels and 3+ rows per level "
             f"(current counts: {vc.to_dict()}).")
    st.stop()

with st.sidebar.expander("Model & dashboard settings"):
    depth = st.slider("Decision Tree max depth", 3, 12, 6)
    poor_cut = st.slider("Priority area: % of samples Marginal/Not Suitable at least", 10, 80, 40, 5)
    eng_mode = st.radio("Model inputs",
                        ["Soil properties + crop only", "Also include crop-matching scores"], index=0,
                        help="The second option feeds the six rule factor scores to the models. Accuracy rises "
                             "sharply, but only because the label is built from those same scores (circular).")
    eng = eng_mode.startswith("Also")

st.sidebar.header("Filters")
f_brgy = st.sidebar.multiselect("Barangay", sorted(df["barangay"].unique()))
f_crop = st.sidebar.multiselect("Crop type", [c for c in R.CROPS if c in set(df["crop_type"])])
f_tex = st.sidebar.multiselect("Soil texture", sorted(df["soil_texture"].unique()))
f_lvl = st.sidebar.multiselect("Suitability level", R.LEVELS)
st.sidebar.caption("Empty filter = all values. Models are trained on all cleaned records.")

dff = df.copy()
for col, sel in [("barangay", f_brgy), ("crop_type", f_crop), ("soil_texture", f_tex), ("suitability_level", f_lvl)]:
    if sel:
        dff = dff[dff[col].isin(sel)]
if dff.empty:
    st.warning("No records match the selected filters.")
    st.stop()

res = train_models(df, depth, eng)
feats = res["features"]
best = res["metrics"].sort_values("Accuracy", ascending=False).iloc[0]
km = run_kmeans(df)
bsum = barangay_summary(dff, float(poor_cut))
bsum["soil_improvement_actions"] = bsum["barangay"].map(lambda b: barangay_actions(dff, b))

# ----------------------------------------------------------------------------
# HEADER + KPI CARDS
# ----------------------------------------------------------------------------
st.title("Soil-Based Crop Suitability - Bunawan, Agusan del Sur")
st.caption("Decision Tree classification and decision support for crop planning (MAO and farmers)")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total soil samples", f"{len(dff):,}")
k2.metric("% highly suitable", f"{(dff['suitability_level'] == 'Highly Suitable').mean() * 100:.1f}%")
k3.metric("Priority areas", f"{int(bsum['priority_area'].sum())} of {len(bsum)} barangays")
k4.metric(f"Best model accuracy ({best['Model']})", f"{best['Accuracy'] * 100:.1f}%")

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation & Insights", "5 Decision Support", "6 Reporting", "7 Capstone Deliverables"])

# ----------------------------------------------------------------------------
# TAB 1: DATA EXPLORATION
# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)", len(raw))
    c2.metric("Rows used", len(df))
    c3.metric("Barangays", df["barangay"].nunique())
    c4.metric("Crops", df["crop_type"].nunique())
    st.dataframe(dff[REQUIRED + ["suitability_pct", "suitability_level"]].head(20), hide_index=True)
    st.subheader("Summary statistics")
    st.dataframe(dff[["soil_ph", "organic_matter_percent", "suitability_pct"]].describe().T.round(2))

    st.subheader("Distributions")
    a, b = st.columns(2)
    with a:
        show(px.histogram(dff, x="soil_ph", nbins=30, color="crop_type", title="Soil pH"))
        npk = (dff.melt(value_vars=LEVEL_COLS, var_name="nutrient", value_name="level")
               .groupby(["nutrient", "level"]).size().reset_index(name="samples"))
        npk["nutrient"] = npk["nutrient"].str.replace("_level", "")
        show(px.bar(npk, x="nutrient", y="samples", color="level", barmode="group",
                    category_orders={"level": R.NPK_LEVELS}, title="Nitrogen / phosphorus / potassium levels"))
        show(px.histogram(dff, x="drainage", color="drainage", category_orders={"drainage": R.DRAINAGE},
                          title="Drainage"))
    with b:
        show(px.histogram(dff, x="organic_matter_percent", nbins=30, title="Organic matter (%)"))
        show(px.histogram(dff, x="soil_texture", color="soil_texture", title="Soil texture"))
        show(px.histogram(dff, x="flood_prone", color="flood_prone", title="Flood-prone plots"))

    st.subheader("Missing-value analysis (raw data, before imputation)")
    mr = missing_report(raw[REQUIRED])
    a, b = st.columns([1, 2])
    with a:
        table(mr)
    with b:
        show(px.bar(mr, x="column", y="percent", title="% missing per column"))
    st.caption("Handling: numeric -> median of the same barangay (then overall); categorical and N-P-K levels -> most "
               "frequent value of the same barangay (then overall); rows without a valid crop are dropped. "
               "Numeric N-P-K values are converted to Low/Medium/High terciles.")

# ----------------------------------------------------------------------------
# TAB 2: DATA MINING ANALYSIS
# ----------------------------------------------------------------------------
with tabs[1]:
    with st.expander("Documented suitability rules (how suitability_level is created)", expanded=True):
        st.markdown(
            "Each sample is scored for the crop grown on **6 factors** (0 = poor, 1 = acceptable, 2 = optimal; "
            "max 12 points): pH, soil texture, drainage, flooding, fertility (average of N, P, K level) and organic matter.\n\n"
            "- **Highly Suitable**: score >= 80% and no factor at 0\n"
            "- **Moderately Suitable**: score >= 60%\n"
            "- **Marginally Suitable**: score >= 40%\n"
            "- **Not Suitable**: score < 40%\n"
            "- **Limiting factors**: pH, drainage or flooding at 0 caps the level at Marginally Suitable; "
            "three or more factors at 0 -> Not Suitable.\n"
            "- Fertility: average of N, P, K (Low=0, Medium=1, High=2): >= 1.5 -> 2 pts, >= 0.75 -> 1 pt, else 0.")
        table(R.rules_table())
        st.caption("Ranges are ASSUMED general guidance (e.g., rice: pH 5.5-7.0, clay / silty clay, poor-moderate "
                   "drainage; corn: pH 5.8-7.0, loam, good drainage). Confirm with DA-BSWM / PhilRice / PCA / MAO "
                   "and edit rules.py if needed.")

    st.subheader("Classification: Decision Tree (primary) vs Random Forest (comparison)")
    st.caption(f"Target: suitability_level. 80/20 split (train={res['split'][0]}, test={res['split'][1]}), "
               f"random_state=42, Decision Tree max depth = {depth}. Weighted Precision / Recall / F1.")
    st.warning("suitability_level is created by the documented rules from the same soil properties and crop the models "
               "receive, so the models are re-learning those rules from examples, not predicting an independent field "
               "outcome. With raw soil inputs the crop-specific rules are hard to learn from ~300 rows, so accuracy is "
               "modest; if you add the crop-matching scores (sidebar setting) accuracy rises sharply only because the "
               "label is built from those scores. With real data, use expert-validated suitability labels.")
    table(res["metrics"])
    mm = res["metrics"][["Model", "Accuracy", "Precision", "Recall", "F1-score"]].melt(
        id_vars="Model", var_name="Metric", value_name="Score")
    show(px.bar(mm, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 1],
                title="Model comparison"))

    pick = st.radio("Show details for", list(res["cm"]), horizontal=True)
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame(res["cm"][pick], index=R.LEVELS, columns=R.LEVELS)
        show(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual", color="Count"), title=f"Confusion matrix - {pick}"))
    with b:
        imp = res["importance"][pick].sort_values("importance")
        show(px.bar(imp, x="importance", y="feature", orientation="h", title=f"Feature importance - {pick}"))

    st.subheader("Decision Tree rules (readable text)")
    st.code(res["rules"], language="text")
    st.caption("Legend: nitrogen / phosphorus / potassium level: Low=0, Medium=1, High=2; drainage: Poor=0, Moderate=1, "
               "Good=2. crop_type_X, soil_texture_X, flood_prone_Yes: value > 0.5 means 'yes' (for example "
               "crop_type_Rice > 0.5 means the crop is Rice).")
    st.subheader("Decision Tree plot")
    show_depth = st.slider("Levels to draw (deeper trees get crowded)", 2, min(depth, 5), min(3, depth))
    st.pyplot(tree_figure(res["pipes"]["Decision Tree"], res["names"], show_depth))

    st.divider()
    st.subheader("Clustering: K-Means on soil properties")
    st.caption("Features: pH, organic matter, N, P, K, drainage, flood-prone, soil texture (one-hot) - all standardized. "
               "k = highest Silhouette Score; the Elbow curve is supporting evidence. Crop is not used, so clusters "
               "describe soil only.")
    a, b = st.columns(2)
    with a:
        show(px.line(x=km["ks"], y=km["inertia"], markers=True, labels=dict(x="k", y="Inertia (WCSS)"),
                     title="Elbow Method"))
    with b:
        f2 = px.line(x=km["ks"], y=km["sil"], markers=True, labels=dict(x="k", y="Silhouette score"),
                     title="Silhouette Score")
        f2.add_vline(x=km["best_k"], line_dash="dash", line_color="red")
        show(f2)
    st.success(f"Selected k = {km['best_k']}")
    st.markdown("**Cluster profiles in plain language**")
    for _, r in km["prof"].iterrows():
        st.markdown(f"- **{r['cluster']}** ({int(r['samples'])} samples, average suitability "
                    f"{r['avg_suitability_pct']:.0f}%): {r['plain_language_profile']} "
                    f"Best-matching crop by the rules: **{r['best_crop_by_rules']}**.")
    table(km["prof"].drop(columns=["plain_language_profile"]))

# ----------------------------------------------------------------------------
# TAB 3: INTERACTIVE VISUALIZATION
# ----------------------------------------------------------------------------
with tabs[2]:
    a, b = st.columns(2)
    with a:
        show(px.histogram(dff, x="barangay", color="suitability_level", color_discrete_map=LEVEL_COLORS,
                          category_orders={"suitability_level": R.LEVELS}, barnorm="percent",
                          title="Suitability by barangay (%)"))
    with b:
        show(px.histogram(dff, x="crop_type", color="suitability_level", color_discrete_map=LEVEL_COLORS,
                          category_orders={"suitability_level": R.LEVELS}, barnorm="percent",
                          title="Suitability by crop (%)"))
    fs = dff.groupby("crop_type")[R.FACTOR_COLS].mean().rename(columns=R.FACTOR_LABELS).round(2)
    show(px.imshow(fs, text_auto=True, color_continuous_scale="RdYlGn", zmin=0, zmax=2,
                   title="Average factor score by crop (0 = poor, 2 = optimal)"))

    st.subheader("Soil property comparison")
    prop = st.selectbox("Property", ["soil_ph", "organic_matter_percent"])
    a, b = st.columns(2)
    with a:
        show(px.box(dff, x="suitability_level", y=prop, color="suitability_level", color_discrete_map=LEVEL_COLORS,
                    category_orders={"suitability_level": R.LEVELS}, title=f"{PRETTY[prop]} by suitability level"))
    with b:
        ct = pd.crosstab(dff["soil_texture"], dff["suitability_level"]).reindex(columns=R.LEVELS, fill_value=0)
        show(px.imshow(ct, text_auto=True, color_continuous_scale="Greens", title="Soil texture vs suitability"))
    show(px.scatter(dff, x="soil_ph", y="organic_matter_percent", color="suitability_level",
                    color_discrete_map=LEVEL_COLORS, symbol="crop_type", hover_data=["barangay", "soil_texture"],
                    title="pH vs organic matter"))

    st.subheader("Drill-down by barangay")
    sel = st.selectbox("Choose a barangay", sorted(dff["barangay"].unique()))
    d = dff[dff["barangay"] == sel]
    x1, x2, x3 = st.columns(3)
    with x1:
        show(px.pie(d, names="suitability_level", color="suitability_level", color_discrete_map=LEVEL_COLORS,
                    title=f"{sel}: suitability"))
    with x2:
        show(px.histogram(d, x="soil_ph", nbins=15, title=f"{sel}: soil pH"))
    with x3:
        show(px.histogram(d, x="soil_texture", color="drainage", title=f"{sel}: texture and drainage"))
    st.dataframe(d.drop(columns=["sample_no"]).sort_values("suitability_pct"), hide_index=True)

# ----------------------------------------------------------------------------
# TAB 4: INTERPRETATION & INSIGHTS
# ----------------------------------------------------------------------------
insights = []
lvl_share = dff["suitability_level"].value_counts(normalize=True).mul(100).reindex(R.LEVELS).fillna(0)
insights.append("Suitability of current crops: " + ", ".join(f"{k} {v:.0f}%" for k, v in lvl_share.items()) + ".")
cmat = R.crop_matrix(dff).mean().sort_values(ascending=False)
insights.append(f"Across the selected soils, {cmat.index[0]} is the best-matching crop by the rules "
                f"({cmat.iloc[0]:.0f}% average suitability) and {cmat.index[-1]} the weakest ({cmat.iloc[-1]:.0f}%).")
fmean = (dff[R.FACTOR_COLS].mean() / 2 * 100).sort_values()
insights.append(f"Most limiting soil factor: {R.FACTOR_LABELS[fmean.index[0]]} (average {fmean.iloc[0]:.0f}% of the "
                f"maximum score), followed by {R.FACTOR_LABELS[fmean.index[1]]} ({fmean.iloc[1]:.0f}%).")
ph_by = dff.groupby("suitability_level")["soil_ph"].mean().reindex(R.LEVELS).dropna()
if len(ph_by) > 1:
    insights.append("Average pH by suitability level: " + ", ".join(f"{k} {v:.1f}" for k, v in ph_by.items()) + ".")
fl = (dff["flood_prone"] == "Yes").mean() * 100
insights.append(f"{fl:.0f}% of the samples come from flood-prone plots; flooding limits every crop except rice "
                "and coconut (partly tolerant) under the rules.")
topf = res["importance"]["Decision Tree"].iloc[0]
insights.append(f"The Decision Tree relies most on '{topf['feature']}' (importance {topf['importance']:.2f}); "
                f"Decision Tree accuracy is {res['metrics'].set_index('Model').loc['Decision Tree', 'Accuracy'] * 100:.1f}% "
                f"vs Random Forest {res['metrics'].set_index('Model').loc['Random Forest', 'Accuracy'] * 100:.1f}%.")
insights.append(f"K-Means found {km['best_k']} soil groups; see their plain-language profiles in the Data Mining tab.")
insights.append(f"Highest-priority barangay: **{bsum.iloc[0]['barangay']}** ({bsum.iloc[0]['pct_poor']:.0f}% of samples "
                "Marginally/Not Suitable).")

with tabs[3]:
    st.subheader("Which soil properties drive suitability?")
    for t in insights:
        st.markdown(f"- {t}")
    imp_dt = res["importance"]["Decision Tree"].head(5).copy()
    imp_dt["importance"] = imp_dt["importance"].round(3)
    st.markdown("**Top factors used by the Decision Tree**")
    table(imp_dt)
    st.info("Insights are computed from the data currently loaded. With synthetic data they only demonstrate the method; "
            "re-read them after loading real soil reports. Suitability here follows the documented rules - it is not a "
            "yield guarantee.")
    with st.expander("How to read the model outputs"):
        st.markdown("- **Accuracy**: share of test samples given the correct suitability level.\n"
                    "- **Precision / Recall / F1**: quality per class, averaged (weighted).\n"
                    "- **Confusion matrix**: rows = actual level, columns = predicted level.\n"
                    "- **Feature importance**: which soil properties the model used most.\n"
                    "- **Decision rules**: if/then paths a farmer or officer can follow.\n"
                    "- **Clusters**: groups of similar soils, described in plain language.")

# ----------------------------------------------------------------------------
# TAB 5: DECISION SUPPORT
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Priority areas")
    st.caption(f"A barangay is a priority area when at least {poor_cut}% of its samples are Marginally or Not Suitable. "
               "Priority index (0-100) = 50% share Marginal/Not Suitable + 30% low average suitability + 20% share flood-prone.")
    table(bsum[["rank", "barangay", "priority_area", "priority_index", "samples", "pct_poor", "avg_suitability_pct",
                "pct_flood_prone", "avg_ph", "avg_om"]].round(1))
    fig = px.bar(bsum, x="barangay", y="pct_poor", color="priority_area", title="% samples Marginal / Not Suitable")
    fig.add_hline(y=poor_cut, line_dash="dash", line_color="red")
    show(fig)

    st.subheader("Recommended crops per barangay")
    st.caption("Average suitability of every crop for the soils in each barangay (rules-based).")
    table(bsum[["rank", "barangay", "recommended_crops"]])
    cb = crop_by_barangay(dff).round(0)
    show(px.imshow(cb, text_auto=True, color_continuous_scale="RdYlGn", zmin=20, zmax=100,
                   title="Suitability % by barangay and crop"))

    st.subheader("Soil improvement actions per barangay")
    table(bsum[["rank", "barangay", "soil_improvement_actions"]])

    st.divider()
    st.subheader("Prediction tool: enter soil values and a crop")
    p1, p2, p3 = st.columns(3)
    with p1:
        i_crop = st.selectbox("Crop", R.CROPS)
        i_ph = st.number_input("Soil pH", 3.0, 10.0, 6.0, 0.1)
        i_om = st.number_input("Organic matter (%)", 0.0, 20.0, 3.0, 0.1)
    with p2:
        i_n = st.selectbox("Nitrogen", R.NPK_LEVELS, index=1)
        i_p = st.selectbox("Phosphorus", R.NPK_LEVELS, index=1)
        i_k = st.selectbox("Potassium", R.NPK_LEVELS, index=1)
    with p3:
        i_tex = st.selectbox("Soil texture", R.TEXTURES, index=3)
        i_dr = st.selectbox("Drainage", R.DRAINAGE, index=2)
        i_fl = st.selectbox("Flood-prone", ["No", "Yes"])
    one = pd.DataFrame([{"barangay": "Input", "soil_ph": i_ph, "nitrogen_level": i_n, "phosphorus_level": i_p,
                         "potassium_level": i_k, "organic_matter_percent": i_om, "soil_texture": i_tex,
                         "drainage": i_dr, "flood_prone": i_fl, "crop_type": i_crop}])
    sc = R.score_frame(one).iloc[0]
    dt_pipe, rf_pipe = res["pipes"]["Decision Tree"], res["pipes"]["Random Forest"]
    one_full = one.join(R.score_frame(one)[R.FACTOR_COLS])      # adds factor scores when the model uses them
    dt_pred = dt_pipe.predict(one_full[feats])[0]
    rf_pred = rf_pipe.predict(one_full[feats])[0]
    proba = pd.Series(dt_pipe.predict_proba(one_full[feats])[0], index=dt_pipe.classes_).reindex(R.LEVELS).fillna(0)

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(f"### Rule-based result: **{sc['suitability_level']}** ({sc['suitability_pct']:.0f}%)")
        st.markdown(f"Decision Tree prediction: **{dt_pred}**  |  Random Forest prediction: **{rf_pred}**")
        fscore = pd.DataFrame({"Factor": [R.FACTOR_LABELS[c] for c in R.FACTOR_COLS],
                               "Score (0-2)": [int(sc[c]) for c in R.FACTOR_COLS]})
        table(fscore)
    with r2:
        show(px.bar(x=proba.index, y=proba.values, color=proba.index, color_discrete_map=LEVEL_COLORS,
                    labels=dict(x="Suitability level", y="Decision Tree probability"), range_y=[0, 1],
                    title="Decision Tree class probabilities"))
    st.markdown("**Matching Decision Tree rule** (path this record follows):")
    conds = matched_rule(dt_pipe, res["names"], one_full, feats)
    st.markdown(("IF " + "\n\nAND ".join(conds) + f"\n\nTHEN **{dt_pred}**") if conds else f"Predicted **{dt_pred}**")
    st.markdown("**Recommended soil improvement actions:**")
    for a_ in R.improvement_actions(one.iloc[0].to_dict(), sc.to_dict(), i_crop):
        st.markdown(f"- {a_}")
    alt = R.crop_matrix(one).iloc[0].sort_values(ascending=False).rename("suitability_pct").round(0).reset_index()
    alt.columns = ["crop", "suitability_pct"]
    st.markdown("**Crops ranked for this soil** (rules-based)")
    table(alt)
    st.caption("Guidance is general. Confirm fertilizer and lime rates with a soil test and your MAO / BSWM technician.")

# ----------------------------------------------------------------------------
# TAB 6: REPORTING
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Download reports")
    summary = bsum[["rank", "barangay", "priority_area", "priority_index", "samples", "pct_highly", "pct_poor",
                    "avg_suitability_pct", "pct_flood_prone", "recommended_crops", "soil_improvement_actions"]].round(2)
    sections = [("h1", "Bunawan Soil-Based Crop Suitability Report"),
                ("p", f"Soil samples analysed: {len(dff)} (of {len(df)} cleaned records). "
                      f"Highly suitable: {(dff['suitability_level'] == 'Highly Suitable').mean() * 100:.1f}%. "
                      f"Priority areas: {int(bsum['priority_area'].sum())} of {len(bsum)} barangays."),
                ("h2", "Model comparison (80/20 split)"), ("table", res["metrics"]),
                ("p", "Note: suitability_level is rule-based from the model inputs, so the models re-learn the rules; accuracy is not "
                      "evidence of predicting independent field outcomes."),
                ("h2", "Key insights"), ("bullets", [t.replace("**", "") for t in insights]),
                ("h2", "Soil clusters"), ("table", km["prof"][["cluster", "samples", "avg_suitability_pct",
                                                              "best_crop_by_rules", "plain_language_profile"]]),
                ("h2", "Priority barangays, recommended crops and actions"),
                ("table", summary[["rank", "barangay", "priority_area", "priority_index", "pct_poor",
                                   "recommended_crops", "soil_improvement_actions"]]),
                ("h2", "Suitability rules used"), ("table", R.rules_table()),
                ("p", "Rule ranges are assumed general guidance; confirm with DA-BSWM, PhilRice, PCA or MAO.")]
    if upload is None:
        sections.append(("p", "NOTE: generated from SYNTHETIC demo data."))
    a, b, c, d_ = st.columns(4)
    a.download_button("⬇ Barangay summary (CSV)", summary.to_csv(index=False).encode(),
                      "bunawan_crop_suitability_summary.csv", "text/csv")
    b.download_button("⬇ Filtered samples (CSV)", dff.to_csv(index=False).encode(),
                      "bunawan_filtered_soil_samples.csv", "text/csv")
    c.download_button("⬇ Report (HTML)", render_html(sections).encode(), "bunawan_crop_suitability_report.html",
                      "text/html")
    d_.download_button("⬇ Report (Markdown)", render_md(sections).encode(), "bunawan_crop_suitability_report.md",
                       "text/markdown")
    st.caption("Tip: open the HTML report in a browser and use Print -> Save as PDF.")
    with st.expander("Preview report"):
        st.markdown(render_md(sections))

# ----------------------------------------------------------------------------
# TAB 7: CAPSTONE DELIVERABLES
# ----------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Capstone deliverables checklist")
    table(pd.DataFrame({
        "Deliverable": ["Research title proposal", "Problem justification", "Dataset feasibility",
                        "Related literature", "Methodology", "System design",
                        "Expected decision-support outputs", "Research presentation"],
        "Where covered": ["Section 1 below", "Section 2 below", "Section 3 below + Tab 1",
                          "Section 4 below (fill in)", "Section 5 below + Tab 2",
                          "Section 6 below + whole dashboard", "Section 7 below + Tabs 4-5", "Section 8 below"]}))

    with st.expander("1. Research title proposal (titles, domains, beneficiaries)", expanded=True):
        table(pd.DataFrame({
            "Proposed title": [
                "Soil-Based Crop Suitability Classification Using Decision Tree Algorithm with an Interactive Decision Support Dashboard for Crop Planning in Bunawan, Agusan del Sur",
                "Data Mining-Based Analysis of Flood Vulnerability, Fertilizer Usage, and Rice Yield Prediction in Bunawan",
                "Development of a Data Mining-Based Farmer Profiling and Agricultural Assistance Analysis System in Bunawan, Agusan del Sur",
                "Development of a Data Mining-Based Agricultural Post-Harvest Loss Prediction and Storage Monitoring System in Bunawan, Agusan del Sur"],
            "Domain": ["Agriculture / soil and crop planning", "Agriculture + disaster risk",
                       "Agriculture / social services", "Agriculture / post-harvest"],
            "Beneficiaries": ["Farmers, Municipal Agriculture Office",
                              "Municipal Agriculture Office, MDRRMO, rice farmers",
                              "Municipal Agriculture Office, farmers, farmers' associations, LGU",
                              "Farmers, cooperatives, Municipal Agriculture Office"]}))
        st.caption("This dashboard implements the first title. Keep the three titles your adviser requires.")

    with st.expander("2. Problem justification"):
        st.markdown(
            "Farmers decide what to plant mostly by experience. Soil information exists as reports but is not analysed to "
            "show which crops suit which soil conditions. Farmers and the Municipal Agriculture Office need evidence-based "
            "crop recommendations and soil improvement guidance. This study classifies soil-crop suitability with a "
            "Decision Tree (readable if/then rules) and presents the results in a decision support dashboard.")

    with st.expander("3. Dataset feasibility (source, sample records, attributes, access plan)"):
        st.markdown("**Planned sources:** DA-BSWM soil reports / soil test results, MAO soil sampling records, and "
                    "farmer-reported crops per plot.")
        table(pd.DataFrame({"Attribute": REQUIRED,
                            "Type": ["Categorical", "Numeric", "Ordinal (Low/Medium/High)", "Ordinal", "Ordinal",
                                     "Numeric (%)", "Categorical", "Ordinal", "Binary", "Categorical"]}))
        st.markdown("**Sample records** (current data)")
        st.dataframe(raw[REQUIRED].head(5), hide_index=True)
        st.markdown(
            "**Access plan:** (1) request letter / data-sharing agreement with the MAO and DA-BSWM; (2) request "
            "barangay-level soil test results **without farmer names**; (3) agree on units and N-P-K level definitions; "
            "(4) have an agronomist validate the suitability rules; (5) use the synthetic CSV only for testing until "
            "real data arrives.")

    with st.expander("4. Related literature (to complete)"):
        st.markdown(
            "Add 8-15 peer-reviewed or official sources (APA 7). Suggested search topics:\n"
            "- land / soil suitability evaluation for crops (FAO framework, BSWM guidelines)\n"
            "- decision tree and random forest for crop recommendation / suitability classification\n"
            "- soil fertility management and crop requirements for rice, corn, banana, coconut, vegetables, cacao in the Philippines\n"
            "- decision support systems for agricultural planning in LGUs\n\n"
            "Existing systems to compare: DA-BSWM soil information and maps, PhilRice Rice Crop Manager. "
            "Verify every citation yourself before submitting.")

    with st.expander("5. Methodology (data mining techniques and evaluation metrics)"):
        table(pd.DataFrame({
            "Step": ["Preprocessing", "Label creation", "Classification", "Clustering", "Prediction tool", "Evaluation"],
            "Technique": ["Barangay-level median/mode imputation; ordinal + one-hot encoding; scaling for K-Means",
                          "Documented per-crop rule scoring (6 factors) -> 4 suitability levels",
                          "Decision Tree (primary, with readable rules and plot) vs Random Forest, 80/20 split",
                          "K-Means on soil properties; k via Elbow + Silhouette",
                          "Rule score + Decision Tree prediction, matched rule path, improvement actions",
                          "Accuracy, Precision, Recall, F1, confusion matrix, feature importance, cross-validation, silhouette"]}))

    with st.expander("6. System design (wireframe, modules, architecture)"):
        st.graphviz_chart("""
        digraph G { rankdir=LR; node [shape=box, style=rounded];
          "BSWM / MAO soil reports" -> "CSV data";
          "CSV data" -> "Preprocessing";
          "Documented rules" -> "Suitability labels";
          "Preprocessing" -> "Suitability labels";
          "Suitability labels" -> "Decision Tree / Random Forest";
          "Preprocessing" -> "K-Means soil clusters";
          "Decision Tree / Random Forest" -> "Streamlit + Plotly dashboard";
          "K-Means soil clusters" -> "Streamlit + Plotly dashboard";
          "Streamlit + Plotly dashboard" -> "Farmers and MAO"; }
        """)
        table(pd.DataFrame({
            "Module": ["Upload & filters", "Data exploration", "Data mining analysis", "Interactive visualization",
                       "Interpretation & insights", "Decision support + prediction tool", "Reporting"],
            "Purpose": ["Load CSV; filter by barangay, crop, texture, suitability", "Overview, stats, missing values",
                        "Rules, models, tree rules/plot, clusters", "Suitability charts and drill-down",
                        "Which soil properties drive suitability", "Priority areas, crops, actions, predictor",
                        "CSV, HTML and Markdown reports"]}))
        st.code("""+--------------------------------------------------------------+
| SIDEBAR: upload | model settings | barangay/crop/texture/level  |
+--------------------------------------------------------------+
| KPI: soil samples | % highly suitable | priority areas | acc.  |
+--------------------------------------------------------------+
| TABS: Explore | Mining | Visualize | Insights | Decide |      |
|       Report | Deliverables                                  |
+--------------------------------------------------------------+
| RECOMMENDATION PANEL (top priority barangays + crops)        |
+--------------------------------------------------------------+""", language="text")

    with st.expander("7. Expected decision-support outputs"):
        table(pd.DataFrame({
            "Decision / intervention / policy": ["Which crop to plant in which barangay or soil type",
                                                 "Where to focus soil improvement (liming, compost, drainage)",
                                                 "Which barangays get soil testing and technical assistance first",
                                                 "Whether a specific plot suits a chosen crop (prediction tool)"],
            "Supported by": ["Recommended crops table and heatmap", "Soil improvement actions per barangay",
                             "Priority areas and priority index", "Prediction tool with matched rule"]}))

    with st.expander("8. Research presentation (oral defense)"):
        st.markdown(
            "**Suggested flow (10-12 min):** problem -> objectives -> dataset -> suitability rules -> methodology -> "
            "live demo (Mining tab: tree rules; Decision tab: prediction tool) -> insights -> limitations -> recommendations.\n\n"
            "**Likely panel questions:** Who validated the suitability rules? Why is accuracy so high (labels come from the "
            "same features)? Why a Decision Tree? How was k chosen? How are missing values handled? What are the limits of "
            "synthetic data? How will MAO update the rules or data?")

# ----------------------------------------------------------------------------
# RECOMMENDATION PANEL (bottom)
# ----------------------------------------------------------------------------
st.divider()
st.subheader("📌 Recommendation panel")
top = bsum.head(3)
cols = st.columns(len(top))
for col, (_, r) in zip(cols, top.iterrows()):
    with col:
        flag = "PRIORITY AREA" if r["priority_area"] else "monitor"
        st.markdown(f"**#{int(r['rank'])} {r['barangay']}** ({flag})  \nIndex {r['priority_index']:.0f} - "
                    f"{r['pct_poor']:.0f}% Marginal/Not Suitable")
        st.write("Best crops: " + r["recommended_crops"])
        st.write(r["soil_improvement_actions"])
