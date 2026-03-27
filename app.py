import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Page Config ─────────────────────────
st.set_page_config(page_title="AI Salary Dashboard", page_icon="💼", layout="wide")

# ── Dark Theme Styling ──────────────────
st.markdown("""
<style>
body {background-color: #0e1117;}
.main {background-color: #0e1117;}
h1, h2, h3, h4 {color: white;}

.block-container {
    padding-top: 2rem;
}

.metric-card {
    background: linear-gradient(135deg, #1f2937, #111827);
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    color: white;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.4);
}

.stButton>button {
    background: linear-gradient(90deg, #6366f1, #3b82f6);
    color: white;
    border-radius: 10px;
    height: 50px;
    font-size: 16px;
    border: none;
}

.stSelectbox, .stSlider {
    background-color: #1f2937;
}
</style>
""", unsafe_allow_html=True)

# ── Load Model ──────────────────────────
@st.cache_resource
def load_model():
    with open('salary_model.pkl', 'rb') as f:
        return pickle.load(f)

payload = load_model()

model = payload['model']
FEATURES = payload['features']
RESIDUAL_STD = payload['residual_std']
MAPS = payload['maps']

EXP_MAP = MAPS['exp_map']
EMP_MAP = MAPS['emp_map']
SIZE_MAP = MAPS['size_map']
INDUSTRY_MAP = MAPS['industry_map']
JOB_MAP = MAPS['job_title_map']
EDU_MAP = MAPS['education_map']

# ── Header ──────────────────────────────
st.title("💼 AI Salary Intelligence Dashboard")
st.markdown("### Real-time salary prediction powered by Machine Learning")
st.markdown("---")

# ── Inputs ──────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    job_title = st.selectbox("Job Role", sorted(JOB_MAP.keys()))
    experience = st.selectbox("Experience", ["EN", "MI", "SE", "EX"])
    industry = st.selectbox("Industry", sorted(INDUSTRY_MAP.keys()))

with col2:
    employment = st.selectbox("Employment", ["FT", "PT", "CT", "FL"])
    remote = st.selectbox("Work Mode", [0, 50, 100])
    size = st.selectbox("Company Size", ["S", "M", "L"])

with col3:
    education = st.selectbox("Education", ["Associate", "Bachelor", "Master", "PhD"])
    years = st.slider("Years Experience", 0, 20, 3)
    skills = st.slider("Skills", 1, 20, 5)

job_desc = st.slider("Job Description Length", 500, 3000, 1200)
benefits = st.slider("Benefits Score", 1.0, 10.0, 6.0)

st.markdown("###")
predict = st.button("🚀 Predict Salary")

# ── Prediction ──────────────────────────
if predict:

    input_values = {
        'years_experience': years,
        'size_enc': SIZE_MAP[size],
        'remote_ratio': remote,
        'skills_count': skills,
        'industry_enc': INDUSTRY_MAP[industry],
        'exp_enc': EXP_MAP[experience],
        'emp_enc': EMP_MAP[employment],
        'job_title_enc': JOB_MAP[job_title],
        'education_enc': EDU_MAP[education],
        'job_description_length': job_desc,
        'benefits_score': benefits,
    }

    X = np.array([[input_values[f] for f in FEATURES]])
    pred = model.predict(X)[0]

    ci = 1.96 * RESIDUAL_STD
    low = max(0, pred - ci)
    high = pred + ci

    # ── KPI Cards ───────────────────────
    c1, c2, c3 = st.columns(3)

    c1.markdown(f"<div class='metric-card'>💰<br><h2>${pred:,.0f}</h2><p>Predicted</p></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-card'>📉<br><h2>${low:,.0f}</h2><p>Lower</p></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'>📈<br><h2>${high:,.0f}</h2><p>Upper</p></div>", unsafe_allow_html=True)

    st.markdown("## 📊 Key Drivers")

    feat_df = pd.DataFrame({
        'Feature': FEATURES,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(6)

    fig, ax = plt.subplots()
    ax.barh(feat_df['Feature'], feat_df['Importance'])
    ax.set_facecolor('#0e1117')
    ax.tick_params(colors='white')
    plt.gca().invert_yaxis()

    st.pyplot(fig)