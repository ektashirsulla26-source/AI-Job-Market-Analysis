import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Salary Intelligence",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
#  CSS — CLEAN PROFESSIONAL LIGHT THEME
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {
    background-color: #F5F7FA !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #111827;
}

[data-testid="block-container"] {
    padding: 1.5rem 2.5rem 3rem !important;
    max-width: 1380px !important;
}

/* hide streamlit chrome */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }

/* ── TOP NAV BAR ── */
.topnav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #1E293B;
    border-radius: 16px;
    padding: 16px 28px;
    margin-bottom: 24px;
}
.topnav-logo {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 20px;
    color: #FFFFFF;
    letter-spacing: -0.5px;
}
.topnav-logo span { color: #818CF8; }
.topnav-pills { display: flex; gap: 8px; }
.pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 5px 12px;
    border-radius: 20px;
    font-weight: 500;
    letter-spacing: 0.03em;
}
.pill-blue  { background: rgba(129,140,248,0.15); color: #A5B4FC; border: 1px solid rgba(129,140,248,0.3); }
.pill-green { background: rgba(52,211,153,0.12);  color: #6EE7B7; border: 1px solid rgba(52,211,153,0.25); }
.pill-amber { background: rgba(251,191,36,0.12);  color: #FCD34D; border: 1px solid rgba(251,191,36,0.25); }

/* ── KPI TICKER ── */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    margin-bottom: 24px;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 18px 20px 16px;
    position: relative;
    overflow: hidden;
    transition: box-shadow 0.2s, transform 0.2s;
}
.kpi-card:hover { box-shadow: 0 4px 20px rgba(0,0,0,0.08); transform: translateY(-2px); }
.kpi-accent {
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    border-radius: 14px 14px 0 0;
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 22px;
    color: #111827;
    letter-spacing: -0.5px;
    line-height: 1;
}
.kpi-sub {
    font-size: 11px;
    color: #9CA3AF;
    margin-top: 5px;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* ── SECTION HEADER ── */
.sec-hdr {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 16px;
}
.sec-hdr::after { content: ''; flex: 1; height: 1px; background: #E5E7EB; }

/* ── INPUT CARD ── */
.input-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 24px 24px 20px;
    margin-bottom: 20px;
}
.input-card-title {
    font-size: 12px;
    font-weight: 700;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 18px;
    padding-bottom: 12px;
    border-bottom: 1px solid #F3F4F6;
}

/* ── Streamlit widget labels ── */
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #374151 !important;
}

/* selectbox styling */
div[data-baseweb="select"] > div {
    background-color: #F9FAFB !important;
    border: 1.5px solid #E5E7EB !important;
    border-radius: 10px !important;
}
div[data-baseweb="select"] span {
    color: #111827 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
div[data-baseweb="select"] > div:focus-within {
    border-color: #6366F1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
}

/* slider accent */
[data-testid="stSlider"] > div > div > div > div {
    background: #6366F1 !important;
}
[data-testid="stSlider"] > div > div > div {
    background: #E5E7EB !important;
}

/* ── PREDICT BUTTON ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #818CF8 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    height: 52px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.3) !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(99,102,241,0.42) !important;
}

/* ── MARKET PANEL ── */
.mkt-card {
    background: #1E293B;
    border-radius: 16px;
    padding: 22px 20px;
    height: 100%;
    min-height: 500px;
}
.mkt-section-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    font-weight: 500;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #334155;
}
.mkt-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid #1E2D40;
}
.mkt-row:last-child { border-bottom: none; }
.mkt-k { font-size: 12px; color: #94A3B8; font-family: 'Plus Jakarta Sans', sans-serif; }
.mkt-v { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #E2E8F0; font-weight: 500; }
.mkt-spacer { height: 14px; }

/* ── RESULT SECTION ── */
.result-header {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    border-radius: 16px;
    padding: 28px 32px;
    margin: 20px 0 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.rh-left-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: rgba(255,255,255,0.55);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}
.rh-salary {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 52px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -2px;
    line-height: 1;
}
.rh-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: rgba(255,255,255,0.45);
    margin-top: 6px;
}
.rh-right { text-align: right; }
.rh-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 30px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 10px;
}
.badge-low  { background: rgba(248,113,113,0.2); color: #FCA5A5; border: 1px solid rgba(248,113,113,0.35); }
.badge-mid  { background: rgba(251,191,36,0.2);  color: #FDE68A; border: 1px solid rgba(251,191,36,0.35); }
.badge-high { background: rgba(52,211,153,0.2);  color: #6EE7B7; border: 1px solid rgba(52,211,153,0.35); }
.rh-vs { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: rgba(255,255,255,0.55); margin-top: 4px; }

/* ── THREE CI CARDS ── */
.ci-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; margin-bottom: 20px; }
.ci-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 20px 22px;
    text-align: center;
}
.ci-card-pred { border-color: #C7D2FE; background: #EEF2FF; }
.ci-lbl { font-family:'JetBrains Mono',monospace; font-size:10px; color:#6B7280; text-transform:uppercase; letter-spacing:.1em; margin-bottom:8px; }
.ci-val { font-family:'Plus Jakarta Sans',sans-serif; font-size:28px; font-weight:800; letter-spacing:-1px; line-height:1; }
.ci-val-pred { color: #4F46E5; }
.ci-val-low  { color: #EF4444; }
.ci-val-high { color: #10B981; }
.ci-sub { font-size:11px; color:#9CA3AF; margin-top:6px; }

/* ── RANGE BAR ── */
.range-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 20px;
}
.range-title { font-family:'JetBrains Mono',monospace; font-size:10px; color:#9CA3AF; text-transform:uppercase; letter-spacing:.12em; margin-bottom:14px; }
.range-labels { display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:12px; margin-bottom:8px; }
.range-track { width:100%; height:10px; background:#F3F4F6; border-radius:10px; position:relative; }
.range-fill { position:absolute; top:0; left:0; right:0; bottom:0; border-radius:10px; background:linear-gradient(90deg,#FCA5A5 0%,#C7D2FE 50%,#6EE7B7 100%); }
.range-pin { position:absolute; top:-5px; width:20px; height:20px; background:#FFFFFF; border-radius:50%; transform:translateX(-50%); border:3px solid #6366F1; box-shadow:0 2px 8px rgba(99,102,241,0.35); }
.range-foot { display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:10px; color:#9CA3AF; margin-top:8px; }

/* ── ANALYSIS CARDS ── */
.acharts-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
.achart-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 22px 22px 14px;
}
.achart-title { font-size:13px; font-weight:700; color:#111827; margin-bottom:4px; }
.achart-sub { font-size:11px; color:#9CA3AF; margin-bottom:16px; }

/* ── INSIGHT TABLE ── */
.ins-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 20px;
}
.ins-title { font-size:13px; font-weight:700; color:#111827; margin-bottom:14px; padding-bottom:10px; border-bottom:1px solid #F3F4F6; }
.ins-row { display:flex; justify-content:space-between; align-items:center; padding:9px 0; border-bottom:1px solid #F9FAFB; }
.ins-row:last-child { border-bottom:none; }
.ins-k { font-size:13px; color:#6B7280; font-family:'Plus Jakarta Sans',sans-serif; }
.ins-v { font-family:'JetBrains Mono',monospace; font-size:13px; color:#111827; font-weight:500; }

/* ── FOOTER ── */
.footer {
    margin-top: 36px;
    padding: 16px 0;
    border-top: 1px solid #E5E7EB;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.footer span { font-family:'JetBrains Mono',monospace; font-size:10px; color:#9CA3AF; letter-spacing:.06em; }

[data-testid="stMarkdownContainer"] hr { border:none; height:1px; background:#E5E7EB; margin:18px 0; }
[data-testid="stExpander"] { background:#FFFFFF; border:1px solid #E5E7EB !important; border-radius:12px !important; }
[data-testid="stExpander"] summary { font-family:'JetBrains Mono',monospace !important; font-size:11px !important; color:#6B7280 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open('salary_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("❌  salary_model.pkl not found. Run the notebook to generate it.")
        st.stop()

payload      = load_model()
model        = payload['model']
FEATURES     = payload['features']
RESIDUAL_STD = payload['residual_std']
MODEL_MAE    = payload['mae']
MODEL_R2     = payload['r2']
MAPS         = payload['maps']

EXP_MAP      = MAPS['exp_map']
EMP_MAP      = MAPS['emp_map']
SIZE_MAP     = MAPS['size_map']
INDUSTRY_MAP = MAPS['industry_map']
JOB_MAP      = MAPS['job_title_map']
EDU_MAP      = MAPS['education_map']

EXP_LABEL  = {"EN": "Entry Level", "MI": "Mid Level", "SE": "Senior Level", "EX": "Executive"}
EMP_LABEL  = {"FT": "Full Time",   "PT": "Part Time", "CT": "Contract",     "FL": "Freelance"}
SIZE_LABEL = {"S": "Small",        "M": "Medium",      "L": "Large"}
WORK_LABEL = {0: "Onsite",         50: "Hybrid",       100: "Remote"}
BENCH      = {"EN": 63133, "MI": 87955, "SE": 122188, "EX": 187724}
CLEAN_FEAT = {
    'years_experience': 'Years Exp.', 'size_enc': 'Company Size',
    'remote_ratio': 'Work Mode',      'skills_count': 'Skills Count',
    'industry_enc': 'Industry',       'exp_enc': 'Experience Level',
    'emp_enc': 'Employment',          'job_title_enc': 'Job Title',
    'education_enc': 'Education',     'job_description_length': 'JD Length',
    'benefits_score': 'Benefits Score'
}


# ─────────────────────────────────────────────
#  TOP NAV
# ─────────────────────────────────────────────
st.markdown("""
<div class="topnav">
  <div class="topnav-logo">AI Salary <span>Intelligence</span></div>
  <div class="topnav-pills">
    <div class="pill pill-blue">GradientBoosting · R²=0.647</div>
    <div class="pill pill-green">15,000 AI Job Postings</div>
    <div class="pill pill-amber">MAE = $23,812</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  KPI TICKER
# ─────────────────────────────────────────────
st.markdown("""
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-accent" style="background:linear-gradient(90deg,#6366F1,#818CF8)"></div>
    <div class="kpi-label">Total Jobs</div>
    <div class="kpi-value">15,000</div>
    <div class="kpi-sub">AI postings analyzed</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-accent" style="background:linear-gradient(90deg,#06B6D4,#0284C7)"></div>
    <div class="kpi-label">Market Average</div>
    <div class="kpi-value">$115,349</div>
    <div class="kpi-sub">Global mean salary</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-accent" style="background:linear-gradient(90deg,#10B981,#059669)"></div>
    <div class="kpi-label">Salary Ceiling</div>
    <div class="kpi-value">$399,095</div>
    <div class="kpi-sub">Highest observed salary</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-accent" style="background:linear-gradient(90deg,#F59E0B,#D97706)"></div>
    <div class="kpi-label">Model Accuracy</div>
    <div class="kpi-value">R² 0.647</div>
    <div class="kpi-sub">GradientBoosting regressor</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-accent" style="background:linear-gradient(90deg,#EC4899,#DB2777)"></div>
    <div class="kpi-label">Top Skill</div>
    <div class="kpi-value">Python</div>
    <div class="kpi-sub">In 29.7% of all job posts</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  INPUT FORM  +  MARKET PANEL
# ─────────────────────────────────────────────
st.markdown('<div class="sec-hdr">Configure Job Profile</div>', unsafe_allow_html=True)

form_col, market_col = st.columns([3, 1], gap="large")

with form_col:
    # ── Row 1: Job, Experience, Industry ─────
    c1, c2, c3 = st.columns(3)
    with c1:
        job_title = st.selectbox(
            "Job Title",
            sorted(JOB_MAP.keys()),
            index=sorted(JOB_MAP.keys()).index("Data Scientist")
        )
    with c2:
        exp_raw  = st.selectbox(
            "Experience Level",
            ["EN — Entry Level", "MI — Mid Level",
             "SE — Senior Level", "EX — Executive"],
            index=1
        )
        exp_code = exp_raw.split(" ")[0]
    with c3:
        industry = st.selectbox("Industry", sorted(INDUSTRY_MAP.keys()))

    # ── Row 2: Employment, Work Mode, Size ───
    c4, c5, c6 = st.columns(3)
    with c4:
        emp_raw  = st.selectbox(
            "Employment Type",
            ["FT — Full Time", "PT — Part Time",
             "CT — Contract",  "FL — Freelance"]
        )
        emp_code = emp_raw.split(" ")[0]
    with c5:
        remote_raw = st.selectbox(
            "Work Mode",
            ["0 — Onsite", "50 — Hybrid", "100 — Remote"],
            index=2
        )
        remote_val = int(remote_raw.split(" ")[0])
    with c6:
        size_raw  = st.selectbox(
            "Company Size",
            ["S — Small", "M — Medium", "L — Large"],
            index=1
        )
        size_code = size_raw.split(" ")[0]

    # ── Row 3: Education + Years ──────────────
    c7, c8 = st.columns(2)
    with c7:
        education = st.selectbox(
            "Education Required",
            ["Associate", "Bachelor", "Master", "PhD"],
            index=1
        )
    with c8:
        years_exp = st.slider("Years of Experience", 0, 20, 4)

    # ── Row 4: Skills + JD Length ─────────────
    c9, c10 = st.columns(2)
    with c9:
        skills      = st.slider("Number of Skills",               1,   20,   5)
    with c10:
        job_desc_len = st.slider("Job Description Length (chars)", 500, 3000, 1200, step=100)

    # ── Benefits ──────────────────────────────
    benefits_score = st.slider(
        "Benefits Score  (1 = poor · 10 = excellent)",
        1.0, 10.0, 6.5, step=0.1
    )

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("💼  Run Salary Analysis", use_container_width=True)


with market_col:
    st.markdown("""
    <div class="mkt-card">
      <div class="mkt-section-title">Salary by Level</div>
      <div class="mkt-row"><span class="mkt-k">Entry Level</span><span class="mkt-v">$63,133</span></div>
      <div class="mkt-row"><span class="mkt-k">Mid Level</span><span class="mkt-v">$87,955</span></div>
      <div class="mkt-row"><span class="mkt-k">Senior Level</span><span class="mkt-v">$122,188</span></div>
      <div class="mkt-row"><span class="mkt-k">Executive</span><span class="mkt-v">$187,724</span></div>

      <div class="mkt-spacer"></div>
      <div class="mkt-section-title">Top Paying Countries</div>
      <div class="mkt-row"><span class="mkt-k">Switzerland</span><span class="mkt-v">$170,639</span></div>
      <div class="mkt-row"><span class="mkt-k">Denmark</span><span class="mkt-v">$165,652</span></div>
      <div class="mkt-row"><span class="mkt-k">Norway</span><span class="mkt-v">$159,491</span></div>
      <div class="mkt-row"><span class="mkt-k">United States</span><span class="mkt-v">$146,833</span></div>
      <div class="mkt-row"><span class="mkt-k">Singapore</span><span class="mkt-v">$128,004</span></div>

      <div class="mkt-spacer"></div>
      <div class="mkt-section-title">In-Demand Skills</div>
      <div class="mkt-row"><span class="mkt-k">Python</span><span class="mkt-v">29.7%</span></div>
      <div class="mkt-row"><span class="mkt-k">SQL</span><span class="mkt-v">22.7%</span></div>
      <div class="mkt-row"><span class="mkt-k">TensorFlow</span><span class="mkt-v">20.1%</span></div>
      <div class="mkt-row"><span class="mkt-k">Kubernetes</span><span class="mkt-v">20.1%</span></div>
      <div class="mkt-row"><span class="mkt-k">PyTorch</span><span class="mkt-v">18.5%</span></div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  PREDICTION RESULTS
# ─────────────────────────────────────────────
if predict_btn:

    input_values = {
        'years_experience':       years_exp,
        'size_enc':               SIZE_MAP[size_code],
        'remote_ratio':           remote_val,
        'skills_count':           skills,
        'industry_enc':           INDUSTRY_MAP[industry],
        'exp_enc':                EXP_MAP[exp_code],
        'emp_enc':                EMP_MAP[emp_code],
        'job_title_enc':          JOB_MAP[job_title],
        'education_enc':          EDU_MAP[education],
        'job_description_length': job_desc_len,
        'benefits_score':         benefits_score,
    }

    X_in = np.array([[input_values[f] for f in FEATURES]])
    pred = model.predict(X_in)[0]
    ci   = 1.96 * RESIDUAL_STD
    low  = max(0, pred - ci)
    high = pred + ci

    bench   = BENCH.get(exp_code, 115349)
    diff    = pred - bench
    diff_pct = (diff / bench) * 100
    sign    = "+" if diff >= 0 else ""
    diff_col = "#10B981" if diff >= 0 else "#EF4444"

    if pred < 70000:    bracket, bc = "Low Salary Band",  "low"
    elif pred < 130000: bracket, bc = "Mid Salary Band",  "mid"
    else:               bracket, bc = "High Salary Band", "high"

    # ── Hero result card ─────────────────────
    st.markdown('<div class="sec-hdr">Prediction Results</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="result-header">
      <div class="rh-left">
        <div class="rh-left-label">Predicted Annual Salary</div>
        <div class="rh-salary">${pred:,.0f}</div>
        <div class="rh-sub">95% confidence interval: ${low:,.0f} – ${high:,.0f}</div>
      </div>
      <div class="rh-right">
        <div class="rh-badge badge-{bc}">{bracket}</div>
        <div class="rh-vs">{EXP_LABEL[exp_code]} market avg: ${bench:,}</div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:13px;color:{diff_col};margin-top:4px;font-weight:600">
          {sign}${abs(diff):,.0f} ({sign}{diff_pct:.1f}%)
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── 3 CI cards ───────────────────────────
    st.markdown(f"""
    <div class="ci-row">
      <div class="ci-card ci-card-pred">
        <div class="ci-lbl">Point Estimate</div>
        <div class="ci-val ci-val-pred">${pred:,.0f}</div>
        <div class="ci-sub">GradientBoosting prediction</div>
      </div>
      <div class="ci-card">
        <div class="ci-lbl">Lower Bound (95% CI)</div>
        <div class="ci-val ci-val-low">${low:,.0f}</div>
        <div class="ci-sub">Pessimistic estimate</div>
      </div>
      <div class="ci-card">
        <div class="ci-lbl">Upper Bound (95% CI)</div>
        <div class="ci-val ci-val-high">${high:,.0f}</div>
        <div class="ci-sub">Optimistic estimate</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Range visualiser ─────────────────────
    total_r = (high - low) if high > low else 1
    pin_pct = max(2, min(98, ((pred - low) / total_r) * 100))

    st.markdown(f"""
    <div class="range-card">
      <div class="range-title">Salary Range Visualiser — 95% Confidence Interval</div>
      <div class="range-labels">
        <span style="color:#EF4444">${low:,.0f}</span>
        <span style="color:#6366F1;font-weight:600">${pred:,.0f}  predicted</span>
        <span style="color:#10B981">${high:,.0f}</span>
      </div>
      <div class="range-track">
        <div class="range-fill"></div>
        <div class="range-pin" style="left:{pin_pct:.1f}%"></div>
      </div>
      <div class="range-foot">
        <span>Lower (−1.96σ)</span>
        <span>Your prediction</span>
        <span>Upper (+1.96σ)</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Two analysis charts ───────────────────
    st.markdown('<div class="sec-hdr">Analysis</div>', unsafe_allow_html=True)
    lc, rc = st.columns(2, gap="medium")

    # Chart 1 — Feature Importance
    with lc:
        st.markdown('<div class="achart-card">', unsafe_allow_html=True)
        st.markdown('<div class="achart-title">Key Salary Drivers</div>', unsafe_allow_html=True)
        st.markdown('<div class="achart-sub">Features ranked by model importance score</div>', unsafe_allow_html=True)

        feat_df = pd.DataFrame({
            'Feature':    FEATURES,
            'Importance': model.feature_importances_
        }).sort_values('Importance')
        feat_df['Label'] = feat_df['Feature'].map(CLEAN_FEAT)
        top8 = feat_df.tail(8)

        bar_colors = ['#E5E7EB'] * len(top8)
        bar_colors[-1] = '#4F46E5'
        bar_colors[-2] = '#6366F1'
        bar_colors[-3] = '#818CF8'

        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        fig.patch.set_facecolor('#FFFFFF')
        ax.set_facecolor('#FFFFFF')

        bars = ax.barh(top8['Label'], top8['Importance'],
                       color=bar_colors, height=0.55, edgecolor='none')

        for bar, val in zip(bars, top8['Importance']):
            ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                    f'{val:.3f}', va='center', ha='left',
                    color='#9CA3AF', fontsize=8.5, fontfamily='monospace')

        ax.set_xlim(0, top8['Importance'].max() * 1.38)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(axis='x', colors='#E5E7EB', labelsize=0)
        ax.tick_params(axis='y', colors='#374151', labelsize=9.5)
        ax.grid(axis='x', color='#F3F4F6', linewidth=0.8)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    # Chart 2 — Benchmark comparison
    with rc:
        st.markdown('<div class="achart-card">', unsafe_allow_html=True)
        st.markdown('<div class="achart-title">Your Prediction vs Market Average</div>', unsafe_allow_html=True)
        st.markdown('<div class="achart-sub">Highlighted bar = your selected experience level</div>', unsafe_allow_html=True)

        levels  = ["Entry\nLevel", "Mid\nLevel", "Senior\nLevel", "Executive"]
        avgs    = [63133, 87955, 122188, 187724]
        codes_b = ["EN", "MI", "SE", "EX"]
        bc2     = ['#4F46E5' if c == exp_code else '#E5E7EB' for c in codes_b]
        tc2     = ['#FFFFFF' if c == exp_code else '#9CA3AF' for c in codes_b]

        fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
        fig2.patch.set_facecolor('#FFFFFF')
        ax2.set_facecolor('#FFFFFF')

        b2 = ax2.bar(levels, avgs, color=bc2, width=0.5, edgecolor='none',
                     zorder=2)

        # prediction dashed line
        ax2.axhline(y=pred, color='#10B981', linewidth=1.8,
                    linestyle='--', zorder=3)
        ax2.text(3.4, pred + 1200, f'${pred:,.0f}',
                 color='#10B981', fontsize=8.5, fontfamily='monospace',
                 va='bottom', fontweight='bold')

        for bar, avg, tc in zip(b2, avgs, tc2):
            ax2.text(bar.get_x() + bar.get_width() / 2, avg * 0.5,
                     f'${avg/1000:.0f}K', ha='center', va='center',
                     color=tc, fontsize=9, fontfamily='monospace', fontweight='bold')

        ax2.set_ylim(0, max(max(avgs), pred) * 1.2)
        ax2.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'${x/1000:.0f}K')
        )
        ax2.tick_params(axis='x', colors='#374151', labelsize=9)
        ax2.tick_params(axis='y', colors='#9CA3AF', labelsize=8.5)
        for sp in ax2.spines.values(): sp.set_visible(False)
        ax2.grid(axis='y', color='#F3F4F6', linewidth=0.8, zorder=0)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig2, use_container_width=True)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Insight summary ───────────────────────
    st.markdown('<div class="sec-hdr">Input Summary</div>', unsafe_allow_html=True)

    summary_rows = [
        ("Job Title",          job_title),
        ("Experience Level",   EXP_LABEL[exp_code]),
        ("Industry",           industry),
        ("Employment Type",    EMP_LABEL[emp_code]),
        ("Work Mode",          WORK_LABEL[remote_val]),
        ("Company Size",       SIZE_LABEL[size_code]),
        ("Education Required", education),
        ("Years of Experience", f"{years_exp} years"),
        ("Number of Skills",   str(skills)),
        ("JD Length",          f"{job_desc_len} characters"),
        ("Benefits Score",     f"{benefits_score} / 10"),
    ]

    mid = len(summary_rows) // 2
    sl, sr = st.columns(2, gap="medium")

    with sl:
        st.markdown('<div class="ins-card"><div class="ins-title">Job & Company Details</div>', unsafe_allow_html=True)
        for k, v in summary_rows[:mid]:
            st.markdown(f'<div class="ins-row"><span class="ins-k">{k}</span><span class="ins-v">{v}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with sr:
        st.markdown('<div class="ins-card"><div class="ins-title">Candidate Profile</div>', unsafe_allow_html=True)
        for k, v in summary_rows[mid:]:
            st.markdown(f'<div class="ins-row"><span class="ins-k">{k}</span><span class="ins-v">{v}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <span>AI SALARY INTELLIGENCE · 15,000 AI JOB POSTINGS · 2024–2025</span>
  <span>GRADIENTBOOSTING REGRESSOR · R²=0.647 · MAE=$23,812 · 95% CI = ±$58,882</span>
</div>
""", unsafe_allow_html=True)