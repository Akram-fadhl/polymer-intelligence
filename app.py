"""
╔══════════════════════════════════════════════════════════════╗
║          POLYMER INTELLIGENCE PLATFORM  v2.0                 ║
║   AI-Driven Property Prediction & Materials Discovery        ║
╚══════════════════════════════════════════════════════════════╝
Run:  streamlit run polymer_dashboard.py
Deps: pip install streamlit plotly rdkit xgboost shap joblib pandas numpy
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os, warnings, base64
from pathlib import Path
from io import BytesIO

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Draw, Descriptors
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PIP · Polymer Intelligence Platform",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR      = Path(r"C:\Users\TP\Desktop\polymer dashboard")
DASHBOARD_CSV = BASE_DIR / "FINAL_polymers_dashboard.csv"
ML_CSV        = BASE_DIR / "FINAL_polymers_ml.csv"
MODEL_DIR     = BASE_DIR / "models"

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">

<style>
/* ── Root tokens ──────────────────────────────────────────── */
:root {
  --bg-base:     #03060f;
  --bg-surface:  #080f1e;
  --bg-card:     #0b1528;
  --bg-hover:    #0f1e36;
  --border:      rgba(6,182,212,0.18);
  --border-glow: rgba(6,182,212,0.55);
  --cyan:        #06b6d4;
  --cyan-dim:    #0891b2;
  --amber:       #f59e0b;
  --emerald:     #10b981;
  --rose:        #f43f5e;
  --violet:      #8b5cf6;
  --text-primary:#e2eaf5;
  --text-muted:  #647fa0;
  --text-dim:    #3d5a80;
  --font-display:"Syne", sans-serif;
  --font-body:   "DM Sans", sans-serif;
  --font-mono:   "JetBrains Mono", monospace;
}

/* ── Global reset ─────────────────────────────────────────── */
html, body, .stApp {
  background: var(--bg-base) !important;
  color: var(--text-primary);
  font-family: var(--font-body);
}

/* ── Animated grid background ─────────────────────────────── */
.stApp::before {
  content: "";
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(6,182,212,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(6,182,212,0.04) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: radial-gradient(ellipse 80% 80% at 50% 0%, black 30%, transparent 100%);
}

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #060e1e 0%, #030610 100%) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { font-family: var(--font-body) !important; }

/* ── Main content z-index ─────────────────────────────────── */
.block-container { position: relative; z-index: 1; padding-top: 1.5rem; }

/* ── Typography ───────────────────────────────────────────── */
h1, h2, h3 {
  font-family: var(--font-display) !important;
  color: var(--text-primary) !important;
  letter-spacing: -0.02em;
}

/* ── Metric overrides ─────────────────────────────────────── */
[data-testid="stMetricValue"] {
  font-family: var(--font-mono) !important;
  font-size: 1.5rem !important;
  color: var(--cyan) !important;
}
[data-testid="stMetricLabel"] {
  font-family: var(--font-body) !important;
  color: var(--text-muted) !important;
  font-size: 0.75rem !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
}

/* ── Input elements ───────────────────────────────────────── */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
.stSelectbox select {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text-primary) !important;
  font-family: var(--font-mono) !important;
  font-size: 0.85rem !important;
}

/* ── Buttons ──────────────────────────────────────────────── */
.stButton > button {
  background: linear-gradient(135deg, var(--cyan-dim), #0369a1) !important;
  border: 1px solid var(--border-glow) !important;
  border-radius: 10px !important;
  color: white !important;
  font-family: var(--font-display) !important;
  font-weight: 600 !important;
  letter-spacing: 0.04em !important;
  padding: 0.5rem 1.4rem !important;
  transition: all 0.2s ease !important;
  box-shadow: 0 0 20px rgba(6,182,212,0.25) !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 0 35px rgba(6,182,212,0.45) !important;
}

/* ── Dataframe ────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  overflow: hidden;
}

/* ── Custom component classes ─────────────────────────────── */
.pip-hero {
  padding: 3rem 2.5rem 2.5rem;
  border-radius: 24px;
  background: linear-gradient(135deg,
    rgba(6,182,212,0.12) 0%,
    rgba(8,15,30,0.9) 50%,
    rgba(139,92,246,0.10) 100%);
  border: 1px solid var(--border);
  margin-bottom: 2rem;
  position: relative;
  overflow: hidden;
}
.pip-hero::after {
  content: "⬡";
  position: absolute; right: 2.5rem; top: 1.5rem;
  font-size: 120px; opacity: 0.04; color: var(--cyan);
  font-family: var(--font-display);
}
.pip-hero-title {
  font-family: var(--font-display);
  font-size: 2.8rem; font-weight: 800;
  letter-spacing: -0.03em;
  background: linear-gradient(90deg, #e2eaf5, var(--cyan));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin-bottom: 0.5rem;
}
.pip-hero-sub {
  font-family: var(--font-mono);
  font-size: 0.85rem; color: var(--text-muted);
  letter-spacing: 0.08em; text-transform: uppercase;
}

.pip-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 1.5rem;
  margin-bottom: 1rem;
  transition: border-color 0.2s, box-shadow 0.2s;
  position: relative; overflow: hidden;
}
.pip-card:hover {
  border-color: var(--border-glow);
  box-shadow: 0 0 30px rgba(6,182,212,0.12);
}
.pip-card-accent {
  position: absolute; top: 0; left: 0;
  width: 3px; height: 100%;
  background: linear-gradient(180deg, var(--cyan), transparent);
  border-radius: 18px 0 0 18px;
}

.pip-stat {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 16px; padding: 1.2rem 1.5rem;
  text-align: center;
}
.pip-stat-number {
  font-family: var(--font-mono);
  font-size: 2rem; font-weight: 500;
  color: var(--cyan);
  line-height: 1;
}
.pip-stat-label {
  font-size: 0.72rem; text-transform: uppercase;
  letter-spacing: 0.1em; color: var(--text-muted);
  margin-top: 0.4rem;
}

.pip-badge {
  display: inline-block;
  background: rgba(6,182,212,0.12);
  border: 1px solid rgba(6,182,212,0.30);
  color: #67e8f9; padding: 0.25rem 0.75rem;
  border-radius: 999px; font-size: 0.72rem;
  font-family: var(--font-mono); letter-spacing: 0.05em;
  margin: 2px;
}
.pip-badge-amber {
  background: rgba(245,158,11,0.12);
  border-color: rgba(245,158,11,0.30);
  color: #fcd34d;
}
.pip-badge-green {
  background: rgba(16,185,129,0.12);
  border-color: rgba(16,185,129,0.30);
  color: #6ee7b7;
}
.pip-badge-violet {
  background: rgba(139,92,246,0.12);
  border-color: rgba(139,92,246,0.30);
  color: #c4b5fd;
}

.pip-insight {
  background: linear-gradient(135deg, rgba(16,185,129,0.10), rgba(6,182,212,0.08));
  border-left: 3px solid var(--emerald);
  border-radius: 14px; padding: 1rem 1.2rem;
  font-family: var(--font-body); font-size: 0.9rem;
  color: #a7f3d0; line-height: 1.65;
}
.pip-warning {
  background: rgba(245,158,11,0.08);
  border-left: 3px solid var(--amber);
  border-radius: 14px; padding: 1rem 1.2rem;
  font-size: 0.85rem; color: #fcd34d;
}
.pip-label {
  font-family: var(--font-mono);
  font-size: 0.7rem; text-transform: uppercase;
  letter-spacing: 0.1em; color: var(--text-muted);
  margin-bottom: 0.3rem;
}
.pip-mono { font-family: var(--font-mono); }
.pip-section-title {
  font-family: var(--font-display); font-size: 1.15rem;
  font-weight: 700; color: var(--text-primary);
  border-bottom: 1px solid var(--border);
  padding-bottom: 0.5rem; margin: 1.5rem 0 1rem;
  letter-spacing: -0.01em;
}
.model-badge {
  display: inline-flex; align-items: center; gap: 0.4rem;
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.3rem 0.7rem;
  font-family: var(--font-mono); font-size: 0.72rem;
  color: var(--text-muted);
}
.model-badge .dot {
  width: 7px; height: 7px; border-radius: 50%;
  display: inline-block;
}
.dot-green  { background: var(--emerald); box-shadow: 0 0 6px var(--emerald); }
.dot-amber  { background: var(--amber);   box-shadow: 0 0 6px var(--amber); }
.dot-red    { background: var(--rose);    box-shadow: 0 0 6px var(--rose); }

.compare-col {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 18px; padding: 1.4rem;
}
.prop-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 0.5rem 0; border-bottom: 1px solid rgba(100,127,160,0.12);
  font-size: 0.85rem;
}
.prop-row:last-child { border-bottom: none; }
.prop-name { color: var(--text-muted); font-family: var(--font-mono); font-size: 0.75rem; }
.prop-val  { color: var(--text-primary); font-family: var(--font-mono); font-weight: 500; }
.prop-val-hi { color: var(--emerald); }
.prop-val-lo { color: var(--rose); }

/* ── Sidebar nav ──────────────────────────────────────────── */
div[data-testid="stRadio"] label {
  font-family: var(--font-body) !important;
  color: var(--text-muted) !important;
  font-size: 0.88rem !important;
  padding: 0.25rem 0 !important;
}
div[data-testid="stRadio"] label:hover { color: var(--cyan) !important; }

/* ── Plotly chart frames ─────────────────────────────────── */
.js-plotly-plot .plotly { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
PROP_LABELS = {
    "Tg_K":                          "Glass Transition Temp.",
    "Tm_K":                          "Melting Temperature",
    "Td_K":                          "Decomposition Temp.",
    "Thermal_Conductivity_W_per_mK": "Thermal Conductivity",
    "Youngs_Modulus_MPa":            "Young's Modulus",
    "Tensile_Strength_MPa":          "Tensile Strength",
    "Refractive_Index":              "Refractive Index",
    "Dielectric_Constant_Total":     "Dielectric Constant",
    "Bandgap_eV":                    "Band Gap",
    "Density":                       "Density",
    "CO2_Permeability_Barrer":       "CO₂ Permeability",
    "O2_Permeability_Barrer":        "O₂ Permeability",
    "N2_Permeability_Barrer":        "N₂ Permeability",
    "H2_Permeability_Barrer":        "H₂ Permeability",
    "Water_Contact_Angle":           "Water Contact Angle",
    "Elongation_at_Break_percentage":"Elongation at Break",
}
PROP_UNITS = {
    "Tg_K": "K", "Tm_K": "K", "Td_K": "K",
    "Thermal_Conductivity_W_per_mK": "W/m·K",
    "Youngs_Modulus_MPa": "MPa", "Tensile_Strength_MPa": "MPa",
    "Refractive_Index": "", "Dielectric_Constant_Total": "",
    "Bandgap_eV": "eV", "Density": "g/cm³",
    "CO2_Permeability_Barrer": "Barrer",
    "O2_Permeability_Barrer":  "Barrer",
    "N2_Permeability_Barrer":  "Barrer",
    "H2_Permeability_Barrer":  "Barrer",
    "Water_Contact_Angle": "°",
    "Elongation_at_Break_percentage": "%",
}

# Prediction targets (4 main ones)
PRED_TARGETS = [
    "Tg_K",
    "Thermal_Conductivity_W_per_mK",
    "Youngs_Modulus_MPa",
    "Refractive_Index",
]

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(8,15,30,0.8)",
        font=dict(family="DM Sans, sans-serif", color="#94a3b8", size=12),
        title=dict(font=dict(family="Syne, sans-serif", color="#e2eaf5", size=15), x=0.01),
        colorway=["#06b6d4","#f59e0b","#10b981","#8b5cf6","#f43f5e","#3b82f6","#ec4899"],
        xaxis=dict(gridcolor="rgba(6,182,212,0.07)", zerolinecolor="rgba(6,182,212,0.15)",
                   linecolor="rgba(6,182,212,0.2)"),
        yaxis=dict(gridcolor="rgba(6,182,212,0.07)", zerolinecolor="rgba(6,182,212,0.15)",
                   linecolor="rgba(6,182,212,0.2)"),
        legend=dict(bgcolor="rgba(8,15,30,0.8)", bordercolor="rgba(6,182,212,0.2)", borderwidth=1),
        margin=dict(l=40, r=20, t=50, b=40),
    )
)

def ptfig(fig):
    fig.update_layout(**PLOTLY_TEMPLATE["layout"])
    return fig

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DASHBOARD_CSV)
    for col in df.columns:
        if col not in ["Name", "PSMILES", "references", "Reference"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Name"] = df["Name"].fillna("Unknown").astype(str)
    df["PSMILES"] = df["PSMILES"].astype(str)
    named = df[
        (~df["Name"].str.lower().eq("unknown")) &
        (~df["Name"].str.lower().str.startswith("polymer_"))
    ].copy()
    return df, named

@st.cache_resource(show_spinner=False)
def load_models_and_meta():
    models, metas, shapers = {}, {}, {}
    if not MODEL_DIR.exists():
        return models, metas, shapers
    for target in PRED_TARGETS:
        safe = target.replace("/", "_").replace(" ", "_")
        mp  = MODEL_DIR / f"model_{safe}.pkl"
        sp  = MODEL_DIR / f"shap_{safe}.pkl"
        mjp = MODEL_DIR / f"meta_{safe}.json"
        if mp.exists():
            models[target] = joblib.load(mp)
        if sp.exists():
            try: shapers[target] = joblib.load(sp)
            except: pass
        if mjp.exists():
            with open(mjp) as f: metas[target] = json.load(f)
    return models, metas, shapers

df, named_df = load_data()
models, metas, shapers = load_models_and_meta()

# ─────────────────────────────────────────────────────────────
# MOLECULAR HELPERS
# ─────────────────────────────────────────────────────────────
FP_RADIUS = 2
FP_NBITS  = 2048
DESCRIPTOR_LIST = [
    "MolWt","NumHAcceptors","NumHDonors","NumRotatableBonds",
    "NumAromaticRings","RingCount","FractionCSP3","MolLogP","TPSA",
    "NumHeteroatoms","HeavyAtomCount","NumSaturatedRings",
    "NumAliphaticRings","MaxPartialCharge","MinPartialCharge",
]

def normalize_psmiles(s):
    return str(s).strip().replace("[*]","*").replace("[R]","*") \
                         .replace("[R1]","*").replace("[R2]","*")

def mol_from_psmiles(psmiles):
    try:
        m = Chem.MolFromSmiles(normalize_psmiles(psmiles))
        return m
    except: return None

def featurize(psmiles):
    mol = mol_from_psmiles(psmiles)
    if mol is None: return None
    fp  = AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_NBITS)
    fp_arr = np.array(fp)
    desc_arr = []
    for d in DESCRIPTOR_LIST:
        try: desc_arr.append(float(getattr(Descriptors, d)(mol)) or 0.0)
        except: desc_arr.append(0.0)
    return np.concatenate([fp_arr, np.array(desc_arr)])

def mol_image_bytes(psmiles, size=(460, 300)):
    mol = mol_from_psmiles(psmiles)
    if mol is None: return None
    img = Draw.MolToImage(mol, size=size)
    buf = BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()

def tanimoto_sim(s1, s2):
    m1, m2 = mol_from_psmiles(s1), mol_from_psmiles(s2)
    if m1 is None or m2 is None: return 0.0
    fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, FP_RADIUS, nBits=FP_NBITS)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, FP_RADIUS, nBits=FP_NBITS)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

@st.cache_data(show_spinner=False)
def compute_similarity_matrix(_psmiles_list):
    n = len(_psmiles_list)
    fps = []
    for s in _psmiles_list:
        m = mol_from_psmiles(s)
        if m: fps.append(AllChem.GetMorganFingerprintAsBitVect(m, FP_RADIUS, nBits=FP_NBITS))
        else: fps.append(None)
    return fps

def find_similar(base_psmiles, source_df, top_n=8):
    m0 = mol_from_psmiles(base_psmiles)
    if m0 is None: return pd.DataFrame()
    fp0 = AllChem.GetMorganFingerprintAsBitVect(m0, FP_RADIUS, nBits=FP_NBITS)
    rows = []
    for _, r in source_df.iterrows():
        if r["PSMILES"] == base_psmiles: continue
        m = mol_from_psmiles(r["PSMILES"])
        if m is None: continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, FP_RADIUS, nBits=FP_NBITS)
        sim = DataStructs.TanimotoSimilarity(fp0, fp)
        rows.append({"Name": r["Name"], "Similarity": round(sim,4),
                     "Tg_K": r.get("Tg_K", np.nan),
                     "Thermal_Conductivity_W_per_mK": r.get("Thermal_Conductivity_W_per_mK", np.nan),
                     "Youngs_Modulus_MPa": r.get("Youngs_Modulus_MPa", np.nan),
                     "PSMILES": r["PSMILES"]})
    out = pd.DataFrame(rows)
    if out.empty: return out
    return out.sort_values("Similarity", ascending=False).head(top_n)

# ─────────────────────────────────────────────────────────────
# PREDICTION HELPERS
# ─────────────────────────────────────────────────────────────
def predict_properties(psmiles):
    x = featurize(psmiles)
    if x is None: return None
    results = {}
    for target, model in models.items():
        try:
            val = float(model.predict(x.reshape(1,-1))[0])
            meta = metas.get(target, {})
            if meta.get("log_transform", False):
                val = float(np.expm1(val))
            results[target] = {"value": val, "meta": meta}
        except: pass
    return results

def r2_color(r2):
    if r2 is None: return "var(--text-muted)"
    if r2 >= 0.85: return "var(--emerald)"
    if r2 >= 0.70: return "var(--amber)"
    return "var(--rose)"

def r2_dot(r2):
    if r2 is None: return "dot-red"
    if r2 >= 0.85: return "dot-green"
    if r2 >= 0.70: return "dot-amber"
    return "dot-red"

def confidence_label(r2):
    if r2 is None: return "Unknown"
    if r2 >= 0.85: return "High confidence"
    if r2 >= 0.70: return "Good estimate"
    return "Indicative"

# ─────────────────────────────────────────────────────────────
# INSIGHT GENERATOR
# ─────────────────────────────────────────────────────────────
def generate_insight(row_or_dict):
    d = dict(row_or_dict)
    lines = []
    tg = d.get("Tg_K"); tc = d.get("Thermal_Conductivity_W_per_mK")
    ym = d.get("Youngs_Modulus_MPa"); ri = d.get("Refractive_Index")
    td = d.get("Td_K"); ts = d.get("Tensile_Strength_MPa")

    if pd.notna(tg) and tg > 0:
        tg_c = tg - 273.15
        if tg > 473: lines.append(f"High thermal resilience (T<sub>g</sub> = {tg_c:.0f} °C) — suited for demanding temperature environments.")
        elif tg > 373: lines.append(f"Moderate-to-high glass transition (T<sub>g</sub> = {tg_c:.0f} °C) — stable at typical operating conditions.")
        else: lines.append(f"Low glass transition (T<sub>g</sub> = {tg_c:.0f} °C) — provides flexibility and elasticity at ambient conditions.")
    if pd.notna(tc):
        if tc < 0.25: lines.append(f"Excellent thermal insulator (λ = {tc:.3f} W/m·K).")
        elif tc > 1.5: lines.append(f"Notable thermal conductivity (λ = {tc:.3f} W/m·K) — beneficial for heat-dissipation applications.")
    if pd.notna(ym):
        if ym > 3000: lines.append(f"High stiffness (E = {ym:.0f} MPa) — appropriate for load-bearing structural roles.")
        elif ym < 500: lines.append(f"Soft mechanical response (E = {ym:.0f} MPa) — flexible/elastomeric behavior.")
    if pd.notna(ri):
        lines.append(f"Refractive index of {ri:.4f} — {'above' if ri > 1.55 else 'near'} typical polymer range, {'relevant for optical coatings' if ri > 1.55 else 'suitable for transparent applications'}.")
    if not lines:
        lines.append("Limited property data available. Molecular structure available for similarity-based discovery.")
    return " ".join(lines)

def application_tags(row):
    d = dict(row); tags = []
    tg = d.get("Tg_K"); tc = d.get("Thermal_Conductivity_W_per_mK")
    ym = d.get("Youngs_Modulus_MPa"); ri = d.get("Refractive_Index")
    co2 = d.get("CO2_Permeability_Barrer")
    if pd.notna(tg):
        if tg > 473: tags.append(("High-temp polymer", "amber"))
        if tg < 293: tags.append(("Flexible/Elastomer", "green"))
    if pd.notna(tc):
        if tc < 0.25: tags.append(("Thermal insulator", "cyan"))
        if tc > 1.5:  tags.append(("Heat dissipation", "amber"))
    if pd.notna(ym) and ym > 2500: tags.append(("Structural material", "violet"))
    if pd.notna(ri) and ri > 1.55:  tags.append(("Optical material", "cyan"))
    if pd.notna(co2) and co2 > 100: tags.append(("Membrane separation", "green"))
    if not tags: tags.append(("General polymer", ""))
    return tags

BADGE_MAP = {"amber":"pip-badge-amber","green":"pip-badge-green",
             "violet":"pip-badge-violet","cyan":"pip-badge","":"pip-badge"}

def render_tags(tags):
    return " ".join([f"<span class='{BADGE_MAP.get(c,'pip-badge')}'>{t}</span>" for t,c in tags])

# ─────────────────────────────────────────────────────────────
# RADAR CHART
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# RADAR CHART
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# RADAR CHART
# ─────────────────────────────────────────────────────────────

def hex_to_rgba(hex_color, alpha=0.15):
    hex_color = hex_color.replace("#", "")

    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)

    return f"rgba({r},{g},{b},{alpha})"


def radar_chart(rows_dict, title="Suitability Profile"):
    """rows_dict: {label: row_series}"""

    axes = [
        "Thermal Stability",
        "Mechanical Strength",
        "Insulation",
        "Optical",
        "Flexibility"
    ]

    fig = go.Figure()

    colors = [
        "#06b6d4",
        "#f59e0b",
        "#10b981",
        "#8b5cf6"
    ]

    def _scores(row):
        tg = row.get("Tg_K", np.nan)
        ym = row.get("Youngs_Modulus_MPa", np.nan)
        tc = row.get("Thermal_Conductivity_W_per_mK", np.nan)
        ri = row.get("Refractive_Index", np.nan)
        elo = row.get("Elongation_at_Break_percentage", np.nan)

        def norm(val, col):
            if col not in named_df.columns:
                return 0.5

            s = named_df[col].dropna()

            if len(s) < 2 or pd.isna(val):
                return 0.5

            return float(
                np.clip(
                    (val - s.min()) / (s.max() - s.min() + 1e-9),
                    0,
                    1
                )
            )

        return [
            norm(tg, "Tg_K"),
            norm(ym, "Youngs_Modulus_MPa"),
            1 - norm(tc, "Thermal_Conductivity_W_per_mK") if pd.notna(tc) else 0.5,
            norm(ri, "Refractive_Index"),
            norm(elo, "Elongation_at_Break_percentage"),
        ]

    for i, (lbl, row) in enumerate(rows_dict.items()):
        sc = _scores(row)
        sc_close = sc + [sc[0]]

        line_color = colors[i % len(colors)]
        fill_color = hex_to_rgba(line_color, alpha=0.15)

        fig.add_trace(
            go.Scatterpolar(
                r=sc_close,
                theta=axes + [axes[0]],
                fill="toself",
                name=lbl,
                line=dict(
                    color=line_color,
                    width=2
                ),
                fillcolor=fill_color
            )
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,15,30,0.8)",
        font=dict(
            family="DM Sans, sans-serif",
            color="#94a3b8",
            size=12
        ),
        colorway=[
            "#06b6d4",
            "#f59e0b",
            "#10b981",
            "#8b5cf6",
            "#f43f5e",
            "#3b82f6",
            "#ec4899"
        ],
        legend=dict(
            bgcolor="rgba(8,15,30,0.8)",
            bordercolor="rgba(6,182,212,0.2)",
            borderwidth=1
        ),
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickfont_size=9,
                gridcolor="rgba(6,182,212,0.12)",
                color="#647fa0"
            ),
            angularaxis=dict(
                gridcolor="rgba(6,182,212,0.12)",
                color="#647fa0"
            ),
            bgcolor="rgba(8,15,30,0.6)"
        ),
        title=dict(
            text=title,
            font=dict(
                family="Syne, sans-serif",
                color="#e2eaf5",
                size=14
            ),
            x=0.01
        ),
        height=380,
        margin=dict(l=50, r=50, t=50, b=30)
    )

    return fig
# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem; text-align:center;">
      <div style="font-family:'Syne',sans-serif;font-size:1.3rem;font-weight:800;
                  background:linear-gradient(90deg,#e2eaf5,#06b6d4);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        ⬡ PIP
      </div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;
                  color:#3d5a80;letter-spacing:0.12em;text-transform:uppercase;margin-top:2px;">
        Polymer Intelligence Platform
      </div>
    </div>
    <hr style="border-color:rgba(6,182,212,0.12);margin:0.5rem 0 1rem;">
    """, unsafe_allow_html=True)

    page = st.radio("", [
        "⬡  Overview",
        "🔬  Polymer Explorer",
        "🤖  AI Prediction",
        "⚖️  Compare Polymers",
        "🧪  Similarity Engine",
        "🎯  Application Finder",
        "📊  Analytics Lab",
        "💧  Membrane Module",
    ], label_visibility="collapsed")

    st.markdown("<hr style='border-color:rgba(6,182,212,0.12);margin:1rem 0;'>", unsafe_allow_html=True)

    # Model status panel
    st.markdown("<div class='pip-label' style='padding:0 0.5rem;'>AI Models</div>", unsafe_allow_html=True)
    for t in PRED_TARGETS:
        meta = metas.get(t, {})
        r2   = meta.get("r2_cv")
        lbl  = PROP_LABELS.get(t, t)
        dot  = r2_dot(r2)
        r2_str = f"R²={r2:.3f}" if r2 else "not loaded"
        st.markdown(
            f"<div class='model-badge' style='margin:3px 4px;display:flex;'>"
            f"<span class='dot {dot}'></span>&nbsp;{lbl[:22]}&nbsp;"
            f"<span style='margin-left:auto;color:#3d5a80;'>{r2_str}</span></div>",
            unsafe_allow_html=True
        )

    st.markdown(f"""
    <hr style='border-color:rgba(6,182,212,0.12);margin:1rem 0;'>
    <div style='font-family:var(--font-mono);font-size:0.65rem;color:#3d5a80;padding:0 0.5rem;'>
    Dataset · {len(df):,} records<br>
    Named polymers · {len(named_df):,}<br>
    Properties · {df.shape[1]} columns
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════
if page == "⬡  Overview":
    st.markdown("""
    <div class='pip-hero'>
      <div class='pip-hero-title'>Polymer Intelligence Platform</div>
      <div class='pip-hero-sub'>AI-driven property prediction · molecular discovery · materials analytics</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Stats row
    s1,s2,s3,s4,s5 = st.columns(5)
    stats = [
        (len(df), "Total Records"),
        (len(named_df), "Named Polymers"),
        (len(models), "AI Models"),
        (len([c for c in df.columns if c in PROP_LABELS]), "Properties"),
        (int(named_df["completeness_score"].ge(5).sum()) if "completeness_score" in named_df.columns else "—", "Rich Profiles"),
    ]
    for col, (num, lbl) in zip([s1,s2,s3,s4,s5], stats):
        with col:
            st.markdown(f"""
            <div class='pip-stat'>
              <div class='pip-stat-number'>{num:,}</div>
              <div class='pip-stat-label'>{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── Module cards
    st.markdown("<div class='pip-section-title'>Platform Modules</div>", unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    modules = [
        ("🤖","AI Prediction","Predict Tg, thermal conductivity, Young's modulus, and refractive index from any PSMILES input using XGBoost models trained on curated polymer data.","cyan"),
        ("🧪","Similarity Engine","Tanimoto fingerprint search across the full database. Find structurally related polymers and explore analogous property profiles.","violet"),
        ("🎯","Application Finder","Multi-criteria AI ranking for high-temperature, insulation, structural, optical, and membrane applications.","amber"),
        ("📊","Analytics Lab","Property correlation maps, distributions, scatter explorer, and parallel coordinate analysis across the full dataset.","green"),
    ]
    for col,(ico,title,desc,color) in zip([c1,c2,c3,c4], modules):
        with col:
            accent_color = {"cyan":"#06b6d4","violet":"#8b5cf6","amber":"#f59e0b","green":"#10b981"}[color]
            st.markdown(f"""
            <div class='pip-card' style='height:200px;'>
              <div class='pip-card-accent' style='background:linear-gradient(180deg,{accent_color},transparent);'></div>
              <div style='font-size:1.8rem;margin-bottom:0.5rem;'>{ico}</div>
              <div style='font-family:var(--font-display);font-size:0.95rem;font-weight:700;
                          color:var(--text-primary);margin-bottom:0.5rem;'>{title}</div>
              <div style='font-size:0.78rem;color:var(--text-muted);line-height:1.5;'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    # ── Coverage chart + distribution
    st.markdown("<div class='pip-section-title'>Dataset Intelligence</div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)

    with ch1:
        cov = [(PROP_LABELS.get(c,c), int(df[c].notna().sum()))
               for c in PROP_LABELS if c in df.columns]
        cov_df = pd.DataFrame(cov, columns=["Property","Available"]).sort_values("Available", ascending=True)
        fig = go.Figure(go.Bar(
            x=cov_df["Available"], y=cov_df["Property"],
            orientation="h",
            marker=dict(
                color=cov_df["Available"],
                colorscale=[[0,"#0891b2"],[1,"#06b6d4"]],
                line=dict(color="rgba(6,182,212,0.3)", width=0.5)
            ),
            text=cov_df["Available"], textposition="outside",
            textfont=dict(family="JetBrains Mono", size=10, color="#647fa0"),
        ))
        ptfig(fig)
        fig.update_layout(title="Property Data Coverage", height=370,
                          xaxis_title="Records Available", yaxis=dict(tickfont_size=10))
        st.plotly_chart(fig, use_container_width=True)

    with ch2:
        if "Tg_K" in named_df.columns:
            tg_data = named_df["Tg_K"].dropna()
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=tg_data - 273.15, nbinsx=40,
                marker=dict(color="#06b6d4", opacity=0.75,
                            line=dict(color="rgba(6,182,212,0.4)", width=0.5)),
                name="Tg Distribution"
            ))
            fig2.add_vline(x=float(tg_data.mean())-273.15,
                           line=dict(color="#f59e0b", dash="dash", width=1.5),
                           annotation_text=f"Mean {(tg_data.mean()-273.15):.0f}°C",
                           annotation_font_color="#f59e0b")
            ptfig(fig2)
            fig2.update_layout(title="Glass Transition Temperature Distribution",
                               height=370, xaxis_title="Tg (°C)", yaxis_title="Count")
            st.plotly_chart(fig2, use_container_width=True)

    # ── Top polymers table
    st.markdown("<div class='pip-section-title'>Most Complete Polymer Profiles</div>", unsafe_allow_html=True)
    if "completeness_score" in named_df.columns:
        top = named_df.nlargest(12, "completeness_score")[
            ["Name","completeness_pct","Tg_K","Thermal_Conductivity_W_per_mK","Youngs_Modulus_MPa","Refractive_Index"]
        ].rename(columns={
            "completeness_pct": "Complete (%)",
            "Tg_K": "Tg (K)",
            "Thermal_Conductivity_W_per_mK": "λ (W/m·K)",
            "Youngs_Modulus_MPa": "E (MPa)",
            "Refractive_Index": "n",
        })
        st.dataframe(top.style.format(precision=3, na_rep="—")
                     .background_gradient(subset=["Complete (%)"], cmap="Blues"),
                     use_container_width=True, height=320)

# ══════════════════════════════════════════════════════════════
#  PAGE: POLYMER EXPLORER
# ══════════════════════════════════════════════════════════════
elif page == "🔬  Polymer Explorer":
    st.markdown("<h2>🔬 Polymer Explorer</h2>", unsafe_allow_html=True)

    left, right = st.columns([1, 1.6])

    with left:
        search = st.text_input("Search polymer", "", placeholder="e.g. PMMA, PLA, polyimide…")
        pool = named_df.copy()
        if search:
            pool = pool[pool["Name"].str.contains(search, case=False, na=False)]
        names = sorted(pool["Name"].unique())
        selected = st.selectbox("Select polymer", names if names else ["—"])

        if selected == "—":
            st.info("No matches. Try a different search term.")
            st.stop()

        row = named_df[named_df["Name"] == selected].iloc[0]

        # Molecule image
        img = mol_image_bytes(row["PSMILES"])
        if img:
            st.image(img, use_container_width=True)
        else:
            st.markdown("<div class='pip-warning'>⚠ Could not render molecular structure.</div>",
                        unsafe_allow_html=True)

        st.markdown(f"<div class='pip-label' style='margin-top:0.7rem;'>PSMILES</div>", unsafe_allow_html=True)
        st.code(row["PSMILES"], language="text")

    with right:
        # Header
        tags = application_tags(row)
        st.markdown(f"""
        <div style='margin-bottom:0.5rem;'>
          <div style='font-family:var(--font-display);font-size:1.6rem;
                      font-weight:800;color:var(--text-primary);'>{row['Name']}</div>
          <div style='margin-top:0.4rem;'>{render_tags(tags)}</div>
        </div>""", unsafe_allow_html=True)

        # Properties grid
        st.markdown("<div class='pip-section-title'>Measured Properties</div>", unsafe_allow_html=True)
        prop_cols = st.columns(3)
        show_props = ["Tg_K","Tm_K","Td_K","Thermal_Conductivity_W_per_mK",
                      "Youngs_Modulus_MPa","Tensile_Strength_MPa","Refractive_Index",
                      "Density","Bandgap_eV","Dielectric_Constant_Total",
                      "Water_Contact_Angle","Elongation_at_Break_percentage"]
        i = 0
        for col_name in show_props:
            if col_name in row.index and pd.notna(row[col_name]):
                with prop_cols[i % 3]:
                    lbl  = PROP_LABELS.get(col_name, col_name)
                    unit = PROP_UNITS.get(col_name, "")
                    val  = row[col_name]
                    st.metric(lbl, f"{val:.4g} {unit}".strip())
                i += 1

        if i == 0:
            st.info("No individual property data available for this polymer.")

        # AI insight
        st.markdown("<div class='pip-section-title'>AI Material Insight</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='pip-insight'>{generate_insight(row)}</div>",
                    unsafe_allow_html=True)

        # Completeness
        if "completeness_pct" in row.index and pd.notna(row["completeness_pct"]):
            pct = row["completeness_pct"]
            st.markdown(f"""
            <div style='margin-top:1rem;'>
              <div class='pip-label'>Data Completeness</div>
              <div style='background:rgba(8,15,30,0.8);border-radius:999px;height:8px;
                          border:1px solid var(--border);overflow:hidden;'>
                <div style='height:100%;width:{pct}%;
                  background:linear-gradient(90deg,#06b6d4,#8b5cf6);border-radius:999px;'>
                </div>
              </div>
              <div class='pip-mono' style='font-size:0.75rem;color:var(--text-muted);margin-top:4px;'>
                {pct:.1f}% of priority properties available
              </div>
            </div>""", unsafe_allow_html=True)

    # Radar chart
    st.markdown("<div class='pip-section-title'>Suitability Profile</div>", unsafe_allow_html=True)
    rc1, rc2 = st.columns([1, 1.2])
    with rc1:
        fig_r = radar_chart({row["Name"]: row})
        st.plotly_chart(fig_r, use_container_width=True)
    with rc2:
        # Gas permeability bar if available
        perm_cols = ["CO2_Permeability_Barrer","O2_Permeability_Barrer",
                     "N2_Permeability_Barrer","H2_Permeability_Barrer"]
        perm_data = {PROP_LABELS[c]: row.get(c, np.nan) for c in perm_cols if c in row.index}
        perm_df = pd.DataFrame(perm_data.items(), columns=["Gas","Permeability"]).dropna()
        if not perm_df.empty:
            fig_p = go.Figure(go.Bar(
                x=perm_df["Gas"], y=perm_df["Permeability"],
                marker_color=["#06b6d4","#10b981","#f59e0b","#8b5cf6"],
                text=perm_df["Permeability"].round(2), textposition="outside",
            ))
            ptfig(fig_p)
            fig_p.update_layout(title="Gas Permeability (Barrer)", height=380)
            st.plotly_chart(fig_p, use_container_width=True)
        else:
            # Similar polymers quick preview
            with st.spinner("Finding similar structures…"):
                sim_df = find_similar(row["PSMILES"], named_df, top_n=5)
            if not sim_df.empty:
                fig_s = go.Figure(go.Bar(
                    x=sim_df["Name"], y=sim_df["Similarity"],
                    marker=dict(color=sim_df["Similarity"],
                                colorscale=[[0,"#0f172a"],[1,"#06b6d4"]]),
                    text=sim_df["Similarity"].round(3), textposition="outside",
                ))
                ptfig(fig_s)
                fig_s.update_layout(title="Top Structurally Similar Polymers",
                                    height=380, yaxis_range=[0,1])
                st.plotly_chart(fig_s, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  PAGE: AI PREDICTION
# ══════════════════════════════════════════════════════════════
elif page == "🤖  AI Prediction":
    st.markdown("<h2>🤖 AI Prediction Center</h2>", unsafe_allow_html=True)

    if not models:
        st.error("No trained models found. Run `polymer_train_models.py` first.")
        st.stop()

    mode = st.radio("Input mode", ["Select from database", "Enter PSMILES manually"],
                    horizontal=True)

    if mode == "Select from database":
        sel = st.selectbox("Polymer", sorted(named_df["Name"].unique()))
        row = named_df[named_df["Name"] == sel].iloc[0]
        psmiles = row["PSMILES"]
        known_row = row
    else:
        psmiles = st.text_area("PSMILES string", value="CC(C([*])=O)O[*]", height=80)
        known_row = None

    col_img, col_run = st.columns([1, 1.8])

    with col_img:
        img = mol_image_bytes(psmiles, size=(400, 260))
        if img:
            st.image(img, caption="Molecular structure (repeating unit)", use_container_width=True)
        else:
            st.markdown("<div class='pip-warning'>⚠ Unable to parse PSMILES structure.</div>",
                        unsafe_allow_html=True)

    with col_run:
        run = st.button("⚡  Run AI Prediction", type="primary", use_container_width=True)

        if run:
            with st.spinner("Computing molecular fingerprints and running models…"):
                preds = predict_properties(psmiles)

            if preds is None:
                st.error("Could not featurize this PSMILES. Please check the input.")
            else:
                st.markdown("<div class='pip-section-title'>Predicted Properties</div>",
                            unsafe_allow_html=True)

                pcols = st.columns(len(preds))
                for i, (target, res) in enumerate(preds.items()):
                    val  = res["value"]
                    meta = res["meta"]
                    r2   = meta.get("r2_cv")
                    lbl  = PROP_LABELS.get(target, target)
                    unit = PROP_UNITS.get(target, "")
                    conf = confidence_label(r2)
                    col_c= r2_color(r2)

                    # Convert Tg to °C as secondary display
                    extra = ""
                    if target == "Tg_K":
                        extra = f"≈ {val-273.15:.1f} °C"

                    with pcols[i]:
                        st.markdown(f"""
                        <div class='pip-card' style='text-align:center;padding:1.2rem 0.8rem;'>
                          <div class='pip-label'>{lbl}</div>
                          <div style='font-family:var(--font-mono);font-size:1.5rem;
                                      font-weight:500;color:#06b6d4;margin:0.3rem 0;'>
                            {val:.4g}
                          </div>
                          <div style='font-size:0.72rem;color:var(--text-muted);'>{unit} {extra}</div>
                          <div style='margin-top:0.6rem;font-family:var(--font-mono);
                                      font-size:0.65rem;color:{col_c};'>
                            {conf} · R²={r2:.3f}
                          </div>
                        </div>""", unsafe_allow_html=True)

                # ── Known vs predicted comparison
                if known_row is not None:
                    st.markdown("<div class='pip-section-title'>Predicted vs Measured</div>",
                                unsafe_allow_html=True)
                    rows_cmp = []
                    for target, res in preds.items():
                        measured = known_row.get(target, np.nan)
                        predicted = res["value"]
                        lbl = PROP_LABELS.get(target, target)
                        unit = PROP_UNITS.get(target, "")
                        err = abs(predicted - measured)/abs(measured)*100 if pd.notna(measured) else None
                        rows_cmp.append({
                            "Property": lbl,
                            "Predicted": f"{predicted:.4g} {unit}",
                            "Measured":  f"{measured:.4g} {unit}" if pd.notna(measured) else "—",
                            "Error (%)": f"{err:.1f}%" if err is not None else "—",
                        })
                    st.dataframe(pd.DataFrame(rows_cmp), use_container_width=True, hide_index=True)

                # ── SHAP explainability
                st.markdown("<div class='pip-section-title'>AI Explainability (SHAP)</div>",
                            unsafe_allow_html=True)

                shap_target = st.selectbox("Explain prediction for:", list(preds.keys()),
                                           format_func=lambda x: PROP_LABELS.get(x, x))

                if shap_target in shapers:
                    try:
                        x_vec = featurize(psmiles).reshape(1, -1)
                        explainer = shapers[shap_target]
                        shap_vals = explainer(x_vec)
                        sv = shap_vals.values[0]

                        n_fp = FP_NBITS
                        desc_names = DESCRIPTOR_LIST
                        feature_names = [f"FP_{i}" for i in range(n_fp)] + desc_names

                        # Top 10 descriptor features + top 10 fingerprint bits
                        desc_sv = sv[n_fp:]
                        fp_sv   = sv[:n_fp]

                        top_desc = sorted(zip(desc_names, desc_sv), key=lambda x: abs(x[1]), reverse=True)[:8]
                        top_fp_idx = np.argsort(np.abs(fp_sv))[::-1][:5]
                        top_fp = [(f"Morgan FP bit {i}", fp_sv[i]) for i in top_fp_idx]

                        all_top = sorted(top_desc + top_fp, key=lambda x: abs(x[1]), reverse=True)[:12]
                        names_s = [x[0] for x in all_top]
                        vals_s  = [x[1] for x in all_top]
                        colors_s = ["#10b981" if v > 0 else "#f43f5e" for v in vals_s]

                        fig_sh = go.Figure(go.Bar(
                            x=vals_s, y=names_s, orientation="h",
                            marker_color=colors_s,
                            text=[f"{v:+.4f}" for v in vals_s],
                            textposition="outside",
                            textfont=dict(family="JetBrains Mono", size=9),
                        ))
                        ptfig(fig_sh)
                        fig_sh.update_layout(
                            title=f"Top Feature Contributions → {PROP_LABELS.get(shap_target, shap_target)}",
                            height=380, xaxis_title="SHAP value (impact on prediction)",
                            yaxis=dict(tickfont_size=10),
                            margin=dict(l=150, r=80, t=50, b=40),
                        )
                        st.plotly_chart(fig_sh, use_container_width=True)
                        st.markdown(
                            "<div class='pip-insight'>"
                            "Green bars push the prediction <b>higher</b>. "
                            "Red bars push it <b>lower</b>. "
                            "Bar length = magnitude of influence. "
                            "RDKit molecular descriptors (e.g., MolWt, logP) "
                            "provide chemically interpretable drivers."
                            "</div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.markdown(
                            f"<div class='pip-warning'>SHAP calculation failed: {e}</div>",
                            unsafe_allow_html=True)
                else:
                    st.markdown(
                        "<div class='pip-warning'>SHAP explainer not available for this property. "
                        "Re-run model training to generate explainers.</div>",
                        unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  PAGE: COMPARE POLYMERS
# ══════════════════════════════════════════════════════════════
elif page == "⚖️  Compare Polymers":
    st.markdown("<h2>⚖️ Polymer Comparison Mode</h2>", unsafe_allow_html=True)

    all_names = sorted(named_df["Name"].unique())
    c1, c2 = st.columns(2)
    with c1:
        p1 = st.selectbox("Polymer A", all_names, index=0)
    with c2:
        p2 = st.selectbox("Polymer B", all_names, index=min(1, len(all_names)-1))

    row1 = named_df[named_df["Name"] == p1].iloc[0]
    row2 = named_df[named_df["Name"] == p2].iloc[0]

    # Images
    i1, i2 = st.columns(2)
    with i1:
        img1 = mol_image_bytes(row1["PSMILES"], (380, 240))
        if img1: st.image(img1, caption=f"{p1} structure")
    with i2:
        img2 = mol_image_bytes(row2["PSMILES"], (380, 240))
        if img2: st.image(img2, caption=f"{p2} structure")

    # Structural similarity
    sim_score = tanimoto_sim(row1["PSMILES"], row2["PSMILES"])
    st.markdown(f"""
    <div style='text-align:center;padding:0.8rem;margin:0.5rem 0;
                background:var(--bg-card);border:1px solid var(--border);border-radius:14px;'>
      <span class='pip-mono' style='color:var(--text-muted);font-size:0.8rem;'>
        Structural Similarity (Tanimoto) · </span>
      <span class='pip-mono' style='color:{"#10b981" if sim_score>0.5 else "#f59e0b" if sim_score>0.2 else "#647fa0"};
                font-size:1.1rem;font-weight:500;'>{sim_score:.4f}</span>
    </div>""", unsafe_allow_html=True)

    # Property comparison table
    st.markdown("<div class='pip-section-title'>Property Comparison</div>", unsafe_allow_html=True)
    compare_props = ["Tg_K","Tm_K","Td_K","Thermal_Conductivity_W_per_mK","Youngs_Modulus_MPa",
                     "Tensile_Strength_MPa","Refractive_Index","Density","Bandgap_eV",
                     "Water_Contact_Angle","Elongation_at_Break_percentage"]

    tc1, tc2, tc3 = st.columns([1.2, 0.4, 1.2])
    with tc1:
        st.markdown(f"<div style='font-family:var(--font-display);font-size:1rem;font-weight:700;"
                    f"color:var(--cyan);margin-bottom:0.8rem;text-align:center;'>{p1}</div>",
                    unsafe_allow_html=True)
    with tc2:
        st.markdown("<div style='text-align:center;color:var(--text-dim);font-size:0.75rem;"
                    "padding-top:0.3rem;'>Property</div>", unsafe_allow_html=True)
    with tc3:
        st.markdown(f"<div style='font-family:var(--font-display);font-size:1rem;font-weight:700;"
                    f"color:#8b5cf6;margin-bottom:0.8rem;text-align:center;'>{p2}</div>",
                    unsafe_allow_html=True)

    for prop in compare_props:
        if prop not in named_df.columns: continue
        v1 = row1.get(prop, np.nan); v2 = row2.get(prop, np.nan)
        if pd.isna(v1) and pd.isna(v2): continue
        lbl  = PROP_LABELS.get(prop, prop)
        unit = PROP_UNITS.get(prop, "")

        def fmt(v): return f"{v:.4g} {unit}".strip() if pd.notna(v) else "—"
        col_1 = "#10b981" if (pd.notna(v1) and pd.notna(v2) and v1 >= v2) else "#e2eaf5"
        col_2 = "#10b981" if (pd.notna(v1) and pd.notna(v2) and v2 > v1)  else "#e2eaf5"
        if pd.isna(v1) or pd.isna(v2): col_1 = col_2 = "#647fa0"

        with tc1:
            st.markdown(f"<div class='prop-row'><span class='prop-val' style='color:{col_1};'>"
                        f"{fmt(v1)}</span></div>", unsafe_allow_html=True)
        with tc2:
            st.markdown(f"<div class='prop-row' style='justify-content:center;'>"
                        f"<span class='prop-name'>{lbl}</span></div>", unsafe_allow_html=True)
        with tc3:
            st.markdown(f"<div class='prop-row'><span class='prop-val' style='color:{col_2};'>"
                        f"{fmt(v2)}</span></div>", unsafe_allow_html=True)

    # Radar overlay
    st.markdown("<div class='pip-section-title'>Suitability Overlay</div>", unsafe_allow_html=True)
    fig_r = radar_chart({p1: row1, p2: row2}, title="Side-by-side Suitability Profile")
    st.plotly_chart(fig_r, use_container_width=True)

    # Bar chart comparison
    chart_props = [p for p in compare_props
                   if p in named_df.columns and pd.notna(row1.get(p)) and pd.notna(row2.get(p))]
    if chart_props:
        fig_b = go.Figure()
        for polymer, row_r, color in [(p1, row1, "#06b6d4"), (p2, row2, "#8b5cf6")]:
            fig_b.add_trace(go.Bar(
                name=polymer,
                x=[PROP_LABELS.get(p,p) for p in chart_props],
                y=[float(row_r[p]) for p in chart_props],
                marker_color=color, opacity=0.85,
            ))
        ptfig(fig_b)
        fig_b.update_layout(barmode="group", title="Shared Property Comparison",
                            height=380, xaxis_tickangle=-30)
        st.plotly_chart(fig_b, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  PAGE: SIMILARITY ENGINE
# ══════════════════════════════════════════════════════════════
elif page == "🧪  Similarity Engine":
    st.markdown("<h2>🧪 Molecular Similarity Engine</h2>", unsafe_allow_html=True)

    si1, si2 = st.columns([1, 1.8])
    with si1:
        input_mode = st.radio("Search by", ["Database polymer", "Custom PSMILES"], horizontal=True)
        if input_mode == "Database polymer":
            sel = st.selectbox("Reference polymer", sorted(named_df["Name"].unique()))
            base_row = named_df[named_df["Name"] == sel].iloc[0]
            base_psmiles = base_row["PSMILES"]
        else:
            base_psmiles = st.text_area("Reference PSMILES", "CC(C([*])=O)O[*]", height=80)
            base_row = None

        top_n = st.slider("Results to return", 4, 15, 8)
        run_sim = st.button("Find Similar Polymers", type="primary", use_container_width=True)

        img = mol_image_bytes(base_psmiles)
        if img: st.image(img, use_container_width=True)

    with si2:
        if run_sim:
            with st.spinner("Computing Tanimoto similarity across database…"):
                sim_df = find_similar(base_psmiles, named_df, top_n=top_n)

            if sim_df.empty:
                st.warning("No similar polymers found.")
            else:
                st.markdown(f"<div class='pip-section-title'>Top {len(sim_df)} Similar Polymers</div>",
                            unsafe_allow_html=True)

                # Similarity heatmap bar
                fig_s = go.Figure()
                fig_s.add_trace(go.Bar(
                    x=sim_df["Similarity"], y=sim_df["Name"],
                    orientation="h",
                    marker=dict(
                        color=sim_df["Similarity"],
                        colorscale=[[0,"#0b1528"],[0.4,"#0891b2"],[1,"#06b6d4"]],
                        line=dict(color="rgba(6,182,212,0.3)",width=0.5)
                    ),
                    text=[f"{v:.3f}" for v in sim_df["Similarity"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono", size=10),
                ))
                ptfig(fig_s)
                fig_s.update_layout(title="Tanimoto Structural Similarity",
                                    height=max(300, top_n*42),
                                    xaxis=dict(title="Similarity Score", range=[0,1.15]),
                                    yaxis=dict(tickfont_size=11))
                st.plotly_chart(fig_s, use_container_width=True)

                # Table
                display_df = sim_df[["Name","Similarity","Tg_K",
                                     "Thermal_Conductivity_W_per_mK","Youngs_Modulus_MPa"]].copy()
                display_df.columns = ["Name","Similarity","Tg (K)","λ (W/m·K)","E (MPa)"]
                st.dataframe(display_df.style.format(precision=3, na_rep="—")
                             .background_gradient(subset=["Similarity"], cmap="Blues"),
                             use_container_width=True, hide_index=True)

                # Show top result structure
                top_r = sim_df.iloc[0]
                img2 = mol_image_bytes(top_r["PSMILES"], (380, 240))
                if img2:
                    st.markdown(f"<div class='pip-label' style='margin-top:0.8rem;'>"
                                f"Most similar: {top_r['Name']} (score={top_r['Similarity']:.3f})</div>",
                                unsafe_allow_html=True)
                    st.image(img2, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  PAGE: APPLICATION FINDER
# ══════════════════════════════════════════════════════════════
elif page == "🎯  Application Finder":
    st.markdown("<h2>🎯 AI Application Finder</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:var(--text-muted);'>Multi-criteria AI ranking — select a target application "
                "and the platform scores all polymers using weighted property percentile analysis.</p>",
                unsafe_allow_html=True)

    APPS = {
        "High-temperature engineering": {
            "weights": {"Tg_K":0.50,"Td_K":0.25,"Youngs_Modulus_MPa":0.15,"Thermal_Conductivity_W_per_mK":0.10},
            "desc": "Aerospace, automotive, electronics — polymers that maintain properties at elevated temperatures.",
            "icon": "🌡️"
        },
        "Thermal insulation": {
            "weights": {"Thermal_Conductivity_W_per_mK":-0.60,"Tg_K":0.25,"Density":-0.15},
            "desc": "Building insulation, cryogenics, packaging — minimize heat transfer.",
            "icon": "🧊"
        },
        "Structural / load-bearing": {
            "weights": {"Youngs_Modulus_MPa":0.50,"Tensile_Strength_MPa":0.30,"Tg_K":0.20},
            "desc": "Mechanical components requiring stiffness, strength, and dimensional stability.",
            "icon": "🏗️"
        },
        "Optical / photonics": {
            "weights": {"Refractive_Index":0.55,"Bandgap_eV":0.25,"Tg_K":0.20},
            "desc": "Lenses, waveguides, coatings — optical clarity and high refractive index.",
            "icon": "🔭"
        },
        "Flexible / elastomeric": {
            "weights": {"Elongation_at_Break_percentage":0.55,"Tg_K":-0.35,"Youngs_Modulus_MPa":-0.10},
            "desc": "Wearables, seals, soft robotics — high elongation and low Tg.",
            "icon": "🩹"
        },
        "Membrane gas separation": {
            "weights": {"CO2_Permeability_Barrer":0.40,"O2_Permeability_Barrer":0.25,
                        "H2_Permeability_Barrer":0.25,"Tg_K":0.10},
            "desc": "CO₂ capture, air separation, hydrogen purification.",
            "icon": "💨"
        },
    }

    sel_app = st.selectbox(
        "Target application",
        list(APPS.keys()),
        format_func=lambda x: f"{APPS[x]['icon']}  {x}"
    )
    app_cfg = APPS[sel_app]

    st.markdown(f"<div class='pip-insight' style='margin-bottom:1rem;'>{app_cfg['desc']}</div>",
                unsafe_allow_html=True)

    # Compute scores
    temp = named_df.copy()
    score = pd.Series(0.0, index=temp.index)
    for col, w in app_cfg["weights"].items():
        if col not in temp.columns: continue
        ranked = temp[col].rank(pct=True)
        score += (ranked.fillna(0.5) * w) if w > 0 else (1 - ranked.fillna(0.5)) * abs(w)

    temp["AI_Score"] = (score / score.max() * 100).round(1)
    ranked_df = temp.nlargest(12, "AI_Score")[
        ["Name","AI_Score","Tg_K","Youngs_Modulus_MPa",
         "Thermal_Conductivity_W_per_mK","Refractive_Index","CO2_Permeability_Barrer"]
    ]

    ac1, ac2 = st.columns([1.2, 1])
    with ac1:
        # Lollipop-style chart
        fig_a = go.Figure()
        fig_a.add_trace(go.Scatter(
            x=ranked_df["AI_Score"], y=ranked_df["Name"],
            mode="markers", marker=dict(size=14, color=ranked_df["AI_Score"],
                                        colorscale=[[0,"#0b1528"],[1,"#06b6d4"]],
                                        line=dict(color="#06b6d4",width=1)),
            name="Score"
        ))
        for _, r in ranked_df.iterrows():
            fig_a.add_shape(type="line",
                            x0=0, x1=r["AI_Score"], y0=r["Name"], y1=r["Name"],
                            line=dict(color="rgba(6,182,212,0.25)", width=1.5))
        ptfig(fig_a)
        fig_a.update_layout(
            title=f"AI Ranking · {sel_app}", height=420,
            xaxis=dict(title="AI Suitability Score (0–100)", range=[0, 108]),
            yaxis=dict(tickfont_size=11), margin=dict(l=120,r=40,t=50,b=40)
        )
        st.plotly_chart(fig_a, use_container_width=True)

    with ac2:
        st.dataframe(
            ranked_df.style.format({"AI_Score":"{:.1f}","Tg_K":"{:.0f}",
                                    "Youngs_Modulus_MPa":"{:.0f}",
                                    "Thermal_Conductivity_W_per_mK":"{:.3f}"}, na_rep="—")
            .background_gradient(subset=["AI_Score"], cmap="Blues"),
            use_container_width=True, height=420, hide_index=True
        )

    # Top candidate deep-dive
    top_r = temp.nlargest(1,"AI_Score").iloc[0]
    st.markdown("<div class='pip-section-title'>Top Candidate Deep-Dive</div>", unsafe_allow_html=True)
    td1, td2 = st.columns([0.9, 1.8])
    with td1:
        img = mol_image_bytes(top_r["PSMILES"])
        if img: st.image(img, caption=top_r["Name"])
    with td2:
        st.markdown(f"""
        <div style='font-family:var(--font-display);font-size:1.3rem;font-weight:800;
                    color:var(--cyan);margin-bottom:0.4rem;'>{top_r['Name']}</div>
        <div style='margin-bottom:0.8rem;'>{render_tags(application_tags(top_r))}</div>
        <div class='pip-insight'><b>AI Score: {top_r['AI_Score']:.1f}/100</b><br><br>
        {generate_insight(top_r)}</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  PAGE: ANALYTICS LAB
# ══════════════════════════════════════════════════════════════
elif page == "📊  Analytics Lab":
    st.markdown("<h2>📊 Analytics Lab</h2>", unsafe_allow_html=True)

    numeric_props = [c for c in PROP_LABELS if c in named_df.columns and named_df[c].notna().sum() > 10]
    prop_options  = {PROP_LABELS.get(c,c): c for c in numeric_props}
    prop_labels   = list(prop_options.keys())

    tab1, tab2, tab3, tab4 = st.tabs(["Scatter Explorer","Correlation Map","Distributions","Parallel Coords"])

    # ── Tab 1: Scatter
    with tab1:
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            x_lbl = st.selectbox("X axis", prop_labels, index=0)
        with sc2:
            y_lbl = st.selectbox("Y axis", prop_labels, index=min(1,len(prop_labels)-1))
        with sc3:
            c_lbl = st.selectbox("Color by", ["None"]+prop_labels, index=0)

        x_col = prop_options[x_lbl]; y_col = prop_options[y_lbl]
        plot_df = named_df.dropna(subset=[x_col, y_col]).copy()

        if c_lbl != "None":
            c_col = prop_options[c_lbl]
            plot_df = plot_df.dropna(subset=[c_col])
            fig_sc = px.scatter(plot_df, x=x_col, y=y_col, color=c_col,
                                hover_name="Name",
                                labels={x_col: x_lbl, y_col: y_lbl, c_col: c_lbl},
                                color_continuous_scale="Teal")
        else:
            fig_sc = px.scatter(plot_df, x=x_col, y=y_col, hover_name="Name",
                                labels={x_col: x_lbl, y_col: y_lbl})
            fig_sc.update_traces(marker=dict(color="#06b6d4", size=7, opacity=0.7,
                                             line=dict(color="rgba(6,182,212,0.4)",width=0.5)))
        ptfig(fig_sc)
        fig_sc.update_layout(title=f"{x_lbl} vs {y_lbl}  (n={len(plot_df)})", height=480)
        st.plotly_chart(fig_sc, use_container_width=True)
        st.caption(f"Showing {len(plot_df):,} polymers with both properties measured.")

    # ── Tab 2: Correlation map
    with tab2:
        corr_cols = [c for c in numeric_props if named_df[c].notna().sum() > 30]
        corr = named_df[corr_cols].corr()
        corr.index   = [PROP_LABELS.get(c,c) for c in corr.index]
        corr.columns = [PROP_LABELS.get(c,c) for c in corr.columns]

        fig_h = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale=[[0,"#f43f5e"],[0.5,"#0b1528"],[1,"#06b6d4"]],
            zmid=0, zmin=-1, zmax=1,
            text=np.round(corr.values,2), texttemplate="%{text}",
            textfont=dict(size=9, family="JetBrains Mono"),
            hoverongaps=False,
        ))
        ptfig(fig_h)
        fig_h.update_layout(title="Property Correlation Matrix", height=520,
                            xaxis=dict(tickangle=-40, tickfont_size=10),
                            yaxis=dict(tickfont_size=10),
                            margin=dict(l=160, b=140, t=50, r=30))
        st.plotly_chart(fig_h, use_container_width=True)

    # ── Tab 3: Distributions
    with tab3:
        d_lbl = st.selectbox("Property", prop_labels, key="dist_prop")
        d_col = prop_options[d_lbl]
        data  = named_df[d_col].dropna()

        if "K" in PROP_UNITS.get(d_col,"") and "Tg" in d_col:
            data_plot = data - 273.15; x_label = f"{d_lbl} (°C)"
        else:
            data_plot = data; x_label = f"{d_lbl} ({PROP_UNITS.get(d_col,'')})".strip("()")

        fig_d = make_subplots(rows=1, cols=2,
                              subplot_titles=("Distribution Histogram","Box & Outliers"))
        fig_d.add_trace(go.Histogram(x=data_plot, nbinsx=35,
                                     marker=dict(color="#06b6d4", opacity=0.75,
                                                 line=dict(color="rgba(6,182,212,0.4)",width=0.5)),
                                     name="Frequency"), row=1, col=1)
        fig_d.add_trace(go.Box(y=data_plot, marker_color="#f59e0b",
                               line_color="#f59e0b", fillcolor="rgba(245,158,11,0.1)",
                               name=d_lbl, boxmean="sd"), row=1, col=2)
        ptfig(fig_d)
        fig_d.update_layout(title=f"{d_lbl} Distribution  (n={len(data):,})", height=420,
                            showlegend=False)
        fig_d.update_xaxes(title_text=x_label, row=1, col=1)
        fig_d.update_yaxes(title_text="Count", row=1, col=1)
        fig_d.update_yaxes(title_text=x_label, row=1, col=2)
        st.plotly_chart(fig_d, use_container_width=True)

        st.markdown(f"""
        <div class='pip-card' style='display:flex;gap:2rem;padding:1rem 1.5rem;'>
          <div><div class='pip-label'>Mean</div>
               <div class='pip-mono' style='color:var(--cyan);'>{data.mean():.4g}</div></div>
          <div><div class='pip-label'>Median</div>
               <div class='pip-mono' style='color:var(--cyan);'>{data.median():.4g}</div></div>
          <div><div class='pip-label'>Std Dev</div>
               <div class='pip-mono' style='color:var(--cyan);'>{data.std():.4g}</div></div>
          <div><div class='pip-label'>Min</div>
               <div class='pip-mono' style='color:var(--cyan);'>{data.min():.4g}</div></div>
          <div><div class='pip-label'>Max</div>
               <div class='pip-mono' style='color:var(--cyan);'>{data.max():.4g}</div></div>
          <div><div class='pip-label'>Records</div>
               <div class='pip-mono' style='color:var(--cyan);'>{len(data):,}</div></div>
        </div>""", unsafe_allow_html=True)

    # ── Tab 4: Parallel coordinates
    with tab4:
        pc_available = [c for c in numeric_props if named_df[c].notna().sum() > 40]
        pc_options   = {PROP_LABELS.get(c,c): c for c in pc_available}
        selected_pc  = st.multiselect(
            "Select properties (4–7 recommended)",
            list(pc_options.keys()),
            default=list(pc_options.keys())[:5]
        )
        if len(selected_pc) >= 2:
            pc_cols = [pc_options[l] for l in selected_pc]
            pc_df   = named_df[["Name"]+pc_cols].dropna()

            dims = [dict(range=[pc_df[c].min(), pc_df[c].max()],
                         label=PROP_LABELS.get(c,c), values=pc_df[c])
                    for c in pc_cols]

            fig_pc = go.Figure(go.Parcoords(
                line=dict(color=pc_df[pc_cols[0]],
                          colorscale=[[0,"#0b1528"],[0.5,"#0891b2"],[1,"#06b6d4"]],
                          showscale=True, cmin=pc_df[pc_cols[0]].min(),
                          cmax=pc_df[pc_cols[0]].max()),
                dimensions=dims,
                labelside="bottom",
                labelfont=dict(family="DM Sans", size=10, color="#647fa0"),
                tickfont=dict(family="DM Sans", size=9, color="#94a3b8"),
                rangefont=dict(family="DM Sans", size=8, color="#647fa0"),
                labelangle=-25,
            ))
            ptfig(fig_pc)
            fig_pc.update_layout(title=f"Multi-property Polymer Landscape (n={len(pc_df)})",
                                  height=480)
            st.plotly_chart(fig_pc, use_container_width=True)
            st.caption("Drag axes to filter. Each line = one polymer.")
        else:
            st.info("Select at least 2 properties.")

# ══════════════════════════════════════════════════════════════
#  PAGE: MEMBRANE MODULE
# ══════════════════════════════════════════════════════════════
elif page == "💧  Membrane Module":
    st.markdown("<h2>💧 Membrane Gas Separation Module</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:var(--text-muted);'>Robeson upper-bound analysis for polymer membranes. "
                "A key tool in CO₂ capture, hydrogen purification, and air separation research.</p>",
                unsafe_allow_html=True)

    perm_pairs = {
        "CO₂/N₂  (Carbon capture)":   ("CO2_Permeability_Barrer","N2_Permeability_Barrer"),
        "O₂/N₂   (Air separation)":   ("O2_Permeability_Barrer","N2_Permeability_Barrer"),
        "H₂/N₂   (Hydrogen purif.)":  ("H2_Permeability_Barrer","N2_Permeability_Barrer"),
        "CO₂/CH₄  (Biogas upgrade)":  ("CO2_Permeability_Barrer","N2_Permeability_Barrer"),
    }
    pair_lbl = st.selectbox("Gas pair", list(perm_pairs.keys()))
    p_fast, p_slow = perm_pairs[pair_lbl]

    if p_fast not in named_df.columns or p_slow not in named_df.columns:
        st.warning("Permeability data not available in current dataset for this pair.")
    else:
        mem_df = named_df.dropna(subset=[p_fast, p_slow]).copy()
        mem_df = mem_df[mem_df[p_fast] > 0][mem_df[p_slow] > 0]
        mem_df["Selectivity"] = mem_df[p_fast] / mem_df[p_slow]
        mem_df["Permeability"] = mem_df[p_fast]

        st.markdown(f"<div class='pip-section-title'>Robeson Plot · {pair_lbl.strip()}"
                    f"  ({len(mem_df)} polymers)</div>", unsafe_allow_html=True)

        fig_rob = go.Figure()

        # Approximate Robeson upper bound (log-linear)
        p_range = np.logspace(np.log10(max(mem_df["Permeability"].min(),0.01)),
                              np.log10(mem_df["Permeability"].max()*1.5), 100)
        ub_sel = 50 * p_range**(-0.20)  # approximate slope for CO2/N2

        fig_rob.add_trace(go.Scatter(
            x=p_range, y=ub_sel, mode="lines",
            line=dict(color="rgba(244,63,94,0.55)", dash="dash", width=1.5),
            name="Robeson upper bound (approx.)",
        ))

        # Color by Tg if available
        color_vals = mem_df["Tg_K"] if "Tg_K" in mem_df.columns else None
        fig_rob.add_trace(go.Scatter(
            x=mem_df["Permeability"], y=mem_df["Selectivity"],
            mode="markers", name="Polymers",
            text=mem_df["Name"],
            marker=dict(
                size=9, opacity=0.85,
                color=color_vals if color_vals is not None else "#06b6d4",
                colorscale="Teal" if color_vals is not None else None,
                showscale=True if color_vals is not None else False,
                colorbar=dict(title="Tg (K)", thickness=12, len=0.7) if color_vals is not None else None,
                line=dict(color="rgba(6,182,212,0.4)", width=0.5),
            ),
            hovertemplate="<b>%{text}</b><br>Perm: %{x:.2f} Barrer<br>Sel: %{y:.2f}<extra></extra>",
        ))

        ptfig(fig_rob)
        fig_rob.update_layout(
            title=f"Robeson Plot: {pair_lbl.strip()}  (color = Tg)",
            height=520,
            xaxis=dict(type="log", title=f"{p_fast.split('_')[0]} Permeability (Barrer)"),
            yaxis=dict(type="log", title=f"Selectivity ({pair_lbl.split('/')[0].strip()}/{pair_lbl.split('/')[1].split()[0].strip()})"),
        )
        st.plotly_chart(fig_rob, use_container_width=True)

        # Top membrane candidates
        st.markdown("<div class='pip-section-title'>Top Membrane Candidates</div>",
                    unsafe_allow_html=True)
        mem_df["Composite_Score"] = (
            mem_df["Permeability"].rank(pct=True)*0.5 +
            mem_df["Selectivity"].rank(pct=True)*0.5
        ) * 100
        top_mem = mem_df.nlargest(10,"Composite_Score")[
            ["Name","Permeability","Selectivity","Composite_Score","Tg_K"]
        ].rename(columns={
            "Permeability": f"{p_fast.split('_')[0]} Perm. (Barrer)",
            "Selectivity":  "Selectivity",
            "Composite_Score": "Score",
            "Tg_K": "Tg (K)"
        })
        st.dataframe(top_mem.style.format(precision=3, na_rep="—")
                     .background_gradient(subset=["Score"], cmap="Blues"),
                     use_container_width=True, hide_index=True)

        st.markdown("<div class='pip-insight'>"
                    "Polymers above the dashed line exceed the Robeson upper bound — "
                    "these represent state-of-the-art separation performance. "
                    "High permeability with high selectivity is the target trade-off for "
                    "industrial membrane design."
                    "</div>", unsafe_allow_html=True)