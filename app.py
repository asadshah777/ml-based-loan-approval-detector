import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ─── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Premium Dark Theme CSS ───────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 40%, #24243e 100%);
        font-family: 'Inter', sans-serif;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
    ::-webkit-scrollbar-thumb { background: rgba(139, 92, 246, 0.3); border-radius: 3px; }

    /* ── Header ── */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa, #818cf8, #6366f1, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: rgba(203, 213, 225, 0.7);
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* ── Glass Card ── */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
    }
    .glass-card-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #c4b5fd;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ── Result Cards ── */
    .result-approved {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15), rgba(52, 211, 153, 0.08));
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    .result-rejected {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(248, 113, 113, 0.08));
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    .result-emoji { font-size: 3rem; margin-bottom: 0.5rem; }
    .result-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .result-approved .result-title { color: #34d399; }
    .result-rejected .result-title { color: #f87171; }

    /* ── Probability Bar ── */
    .prob-container {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .prob-label {
        font-size: 0.85rem;
        color: rgba(203, 213, 225, 0.6);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .prob-value {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .prob-bar-track {
        width: 100%;
        height: 8px;
        background: rgba(255,255,255,0.08);
        border-radius: 4px;
        margin-top: 0.75rem;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.8s ease;
    }

    /* ── Confidence Badge ── */
    .confidence-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.5rem;
    }
    .confidence-high {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .confidence-medium {
        background: rgba(251, 191, 36, 0.2);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.3);
    }
    .confidence-low {
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    /* ── Streamlit Overrides ── */
    h1, h2, h3, h4, h5, h6, p, span, label, .stMarkdown {
        color: #e2e8f0 !important;
    }
    .stSelectbox label, .stNumberInput label {
        color: rgba(196, 181, 253, 0.9) !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #7c3aed, #6366f1, #818cf8) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1.05rem !important;
        letter-spacing: 0.02em;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: rgba(203, 213, 225, 0.7) !important;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99, 102, 241, 0.2) !important;
        color: #a78bfa !important;
    }
    div[data-testid="stExpander"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
    }
    .stDivider {
        border-color: rgba(255,255,255,0.06) !important;
    }

    /* ── Section Header ── */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #c4b5fd !important;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(139, 92, 246, 0.2);
    }

    /* ── Stat Card ── */
    .stat-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .stat-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #a78bfa;
    }
    .stat-label {
        font-size: 0.75rem;
        color: rgba(203, 213, 225, 0.5);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.25rem;
    }

    /* hide default decoration */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    div[data-testid="stDecoration"] {
        display: none;
    }

    /* ── Streamlit Selectbox & Input styling to fix red colors ── */
    :root {
        --primary-color: #818cf8 !important;
    }

    /* Universal focus outline reset to prevent browser default red rings */
    input:focus, select:focus, textarea:focus, button:focus {
        outline: none !important;
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.2) !important;
    }

    /* Selectbox & Input Main Container styling */
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] [data-baseweb="input"] > div,
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background-color: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }

    [data-testid="stSelectbox"]:hover [data-baseweb="select"] > div,
    [data-testid="stNumberInput"]:hover [data-baseweb="input"] > div,
    [data-baseweb="select"]:hover > div,
    [data-baseweb="input"]:hover > div {
        border-color: rgba(129, 140, 248, 0.4) !important;
    }

    [data-testid="stSelectbox"]:focus-within [data-baseweb="select"] > div,
    [data-testid="stNumberInput"]:focus-within [data-baseweb="input"] > div,
    [data-baseweb="select"]:focus-within > div,
    [data-baseweb="input"]:focus-within > div {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 1px #818cf8 !important;
    }

    /* Brute-force kill any deep nested Streamlit validation red borders */
    [data-testid="stSelectbox"]:focus-within div, 
    [data-testid="stNumberInput"]:focus-within div,
    [data-baseweb="select"]:focus-within div,
    [data-baseweb="input"]:focus-within div {
        border-color: #818cf8 !important;
        outline-color: #818cf8 !important;
    }

    /* Number Input spinner buttons styling */
    div[data-testid="stNumberInput"] button {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        color: #e2e8f0 !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stNumberInput"] button:hover {
        background-color: rgba(129, 140, 248, 0.15) !important;
        color: #a78bfa !important;
        border-color: rgba(129, 140, 248, 0.3) !important;
    }
    div[data-testid="stNumberInput"] button:active {
        background-color: rgba(129, 140, 248, 0.3) !important;
        border-color: #818cf8 !important;
    }

    /* Popover/Dropdown Menu portal styling (handles options outside the app container) */
    [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
        background-color: #1a1a3e !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 10px !important;
    }

    /* Dropdown Options list items */
    [role="option"], [data-baseweb="menu"] li {
        color: #cbd5e1 !important;
        background-color: transparent !important;
        transition: background-color 0.2s ease, color 0.2s ease;
    }
    [role="option"]:hover, [data-baseweb="menu"] li:hover {
        background-color: rgba(129, 140, 248, 0.15) !important;
        color: #a78bfa !important;
    }
    [role="option"][aria-selected="true"], [data-baseweb="menu"] li[aria-selected="true"] {
        background-color: rgba(129, 140, 248, 0.25) !important;
        color: #c4b5fd !important;
    }
</style>
""", unsafe_allow_html=True)

# ─── Plotly Dark Template ─────────────────────────────────────
PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=13),
        title_font=dict(color="#c4b5fd", size=16, family="Inter, sans-serif"),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.08)",
            tickfont=dict(color="#94a3b8"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.08)",
            tickfont=dict(color="#94a3b8"),
        ),
        colorway=[
            "#818cf8", "#a78bfa", "#c084fc", "#f472b6",
            "#fb923c", "#34d399", "#38bdf8", "#fbbf24",
        ],
        margin=dict(l=50, r=30, t=60, b=50),
    )
)

ACCENT = "#818cf8"
APPROVED_COLOR = "#34d399"
REJECTED_COLOR = "#f87171"

# ─── Load Assets ──────────────────────────────────────────────
@st.cache_resource
def load_assets():
    model = joblib.load("loan_model.pkl")
    encoders = joblib.load("encoders.pkl")
    return model, encoders

@st.cache_data
def load_dataset():
    df = pd.read_csv("LoanApprovalPrediction.csv")
    if "Loan_ID" in df.columns:
        df.drop("Loan_ID", axis=1, inplace=True)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df

try:
    model, encoders = load_assets()
    raw_data = load_dataset()
except FileNotFoundError:
    st.error("Model, encoders, or dataset not found! Please run `entry.py` first.")
    st.stop()

# ─── Hero ─────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🏦 Loan Approval Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">AI-powered loan eligibility analysis with real-time insights</div>',
    unsafe_allow_html=True,
)

# ─── Quick Stats ──────────────────────────────────────────────
total = len(raw_data)
approved = (raw_data["Loan_Status"] == "Y").sum()
rejected = total - approved
avg_income = int(raw_data["ApplicantIncome"].mean())

s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown(f'<div class="stat-card"><div class="stat-value">{total}</div><div class="stat-label">Total Applications</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown(f'<div class="stat-card"><div class="stat-value" style="color:#34d399">{approved}</div><div class="stat-label">Approved</div></div>', unsafe_allow_html=True)
with s3:
    st.markdown(f'<div class="stat-card"><div class="stat-value" style="color:#f87171">{rejected}</div><div class="stat-label">Rejected</div></div>', unsafe_allow_html=True)
with s4:
    st.markdown(f'<div class="stat-card"><div class="stat-value">${avg_income:,}</div><div class="stat-label">Avg Income</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ─── Input Form ───────────────────────────────────────────────
st.markdown('<div class="section-header">📝 Applicant Details</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="glass-card"><div class="glass-card-header">👤 Personal Information</div>', unsafe_allow_html=True)
    gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
    married = st.selectbox("Married", ["Yes", "No"], key="married")
    dependents = st.selectbox("Dependents", [0.0, 1.0, 2.0, 3.0], key="dependents")
    education = st.selectbox("Education", ["Graduate", "Not Graduate"], key="education")
    self_employed = st.selectbox("Self Employed", ["Yes", "No"], key="self_employed")
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"], key="property_area")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="glass-card"><div class="glass-card-header">💰 Financial Information</div>', unsafe_allow_html=True)
    applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000, step=500, key="app_income")
    coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0.0, value=0.0, step=500.0, key="coapp_income")
    loan_amount = st.number_input("Loan Amount (in thousands $)", min_value=0.0, value=150.0, step=10.0, key="loan_amt")
    loan_amount_term = st.number_input("Loan Term (months)", min_value=0.0, value=360.0, step=30.0, key="loan_term")
    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0],
        format_func=lambda x: "✅ Good (1.0)" if x == 1.0 else "❌ Bad (0.0)",
        key="credit_hist",
    )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("")
predict_btn = st.button("🔮  Predict Loan Approval", use_container_width=True)

# ─── Prediction ───────────────────────────────────────────────
if predict_btn:
    custom_input = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": float(credit_history),
        "Property_Area": property_area,
    }

    input_df = pd.DataFrame([custom_input])

    # Encode
    for col in input_df.columns:
        if col in encoders:
            input_df[col] = encoders[col].transform(input_df[col])

    # Predict + Probability
    custom_pred = model.predict(input_df)
    probabilities = model.predict_proba(input_df)[0]
    final_status = encoders["Loan_Status"].inverse_transform(custom_pred)[0]

    # Map class indices
    classes = encoders["Loan_Status"].classes_  # ['N', 'Y']
    prob_map = {c: p for c, p in zip(classes, probabilities)}
    approval_prob = prob_map.get("Y", 0.0) * 100
    rejection_prob = prob_map.get("N", 0.0) * 100

    st.markdown("---")
    st.markdown('<div class="section-header">🎯 Prediction Result</div>', unsafe_allow_html=True)

    # ── Result Card ──
    rc1, rc2 = st.columns([1.2, 1])

    with rc1:
        if final_status == "Y":
            st.markdown(f"""
            <div class="result-approved">
                <div class="result-emoji">🎉</div>
                <div class="result-title">Loan Approved!</div>
                <p style="color: rgba(52,211,153,0.7); margin:0;">Your application meets the approval criteria.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-rejected">
                <div class="result-emoji">😔</div>
                <div class="result-title">Loan Rejected</div>
                <p style="color: rgba(248,113,113,0.7); margin:0;">Your application does not meet the current criteria.</p>
            </div>
            """, unsafe_allow_html=True)

    with rc2:
        # Confidence badge
        if approval_prob > 70:
            badge_class = "confidence-high"
            badge_text = "High Confidence"
        elif approval_prob > 40:
            badge_class = "confidence-medium"
            badge_text = "Moderate Confidence"
        else:
            badge_class = "confidence-low"
            badge_text = "Low Confidence"

        bar_color = APPROVED_COLOR if final_status == "Y" else REJECTED_COLOR
        display_prob = approval_prob

        st.markdown(f"""
        <div class="prob-container">
            <div class="prob-label">Approval Probability</div>
            <div class="prob-value" style="color:{bar_color}">{display_prob:.1f}%</div>
            <div class="prob-bar-track">
                <div class="prob-bar-fill" style="width:{display_prob}%; background: linear-gradient(90deg, {bar_color}, {ACCENT});"></div>
            </div>
            <div class="confidence-badge {badge_class}" style="margin-top:0.75rem;">{badge_text}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="prob-container" style="margin-top:0.75rem;">
            <div class="prob-label">Rejection Probability</div>
            <div class="prob-value" style="color:{REJECTED_COLOR if rejection_prob > 50 else '#94a3b8'}; font-size:1.4rem">{rejection_prob:.1f}%</div>
            <div class="prob-bar-track">
                <div class="prob-bar-fill" style="width:{rejection_prob}%; background: linear-gradient(90deg, {REJECTED_COLOR}, #fb923c);"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════
    # ─── KEY VISUALIZATIONS ───────────────────────────────────
    # ═══════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Data Insights</div>', unsafe_allow_html=True)

    # ── 1. Correlation Heatmap ──
    st.markdown("##### 🔥 Feature Correlation Heatmap")

    df_encoded = raw_data.copy()
    for col_name in df_encoded.select_dtypes(exclude="number").columns:
        if col_name in encoders:
            df_encoded[col_name] = encoders[col_name].transform(df_encoded[col_name])
        else:
            df_encoded = df_encoded.drop(columns=[col_name])

    corr = df_encoded.corr(numeric_only=True)

    fig_heatmap = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale=[
            [0.0, "#1e1b4b"],
            [0.25, "#312e81"],
            [0.5, "#4f46e5"],
            [0.75, "#818cf8"],
            [1.0, "#c4b5fd"],
        ],
        text=np.around(corr.values, decimals=2),
        texttemplate="%{text}",
        textfont=dict(size=11, color="#e2e8f0"),
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.2f}<extra></extra>",
        colorbar=dict(
            title=dict(text="Corr", font=dict(color="#c4b5fd")),
            tickfont=dict(color="#94a3b8"),
        ),
    ))
    fig_heatmap.update_layout(
        height=500,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=13),
        title_text="Correlation Heatmap",
        title_font=dict(color="#c4b5fd", size=16),
        margin=dict(l=50, r=30, t=60, b=80),
    )
    fig_heatmap.update_xaxes(tickangle=-45, tickfont=dict(color="#94a3b8", size=11))
    fig_heatmap.update_yaxes(tickfont=dict(color="#94a3b8", size=11), autorange="reversed")
    st.plotly_chart(fig_heatmap, use_container_width=True)

    # ── 2. Credit History vs Loan Status ──
    ch_col, fi_col = st.columns(2)

    with ch_col:
        st.markdown("##### 📌 Credit History vs Loan Status")
        ch_data = raw_data.copy()
        ch_data["Credit_History"] = ch_data["Credit_History"].map({1.0: "Good (1)", 0.0: "Bad (0)"})
        ch_grouped = ch_data.groupby(["Credit_History", "Loan_Status"]).size().reset_index(name="Count")
        fig_ch = px.bar(
            ch_grouped, x="Credit_History", y="Count", color="Loan_Status",
            barmode="group", text="Count",
            color_discrete_map={"Y": APPROVED_COLOR, "N": REJECTED_COLOR},
        )
        fig_ch.update_layout(
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#cbd5e1", size=13),
            margin=dict(l=50, r=30, t=60, b=50),
            showlegend=True,
            legend=dict(font=dict(color="#cbd5e1"), bgcolor="rgba(0,0,0,0)"),
        )
        fig_ch.update_traces(textposition="outside", textfont=dict(color="#cbd5e1", size=12))
        st.plotly_chart(fig_ch, use_container_width=True)

    # ── 3. Feature Importance ──
    with fi_col:
        st.markdown("##### 🧠 Feature Importance")
        feature_names = [c for c in raw_data.columns if c != "Loan_Status"]
        importances = model.feature_importances_
        fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        fi_df = fi_df.sort_values("Importance", ascending=True)

        fig_fi = go.Figure(go.Bar(
            x=fi_df["Importance"],
            y=fi_df["Feature"],
            orientation="h",
            marker=dict(
                color=fi_df["Importance"],
                colorscale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#c084fc"]],
            ),
            text=fi_df["Importance"].apply(lambda x: f"{x:.3f}"),
            textposition="outside",
            textfont=dict(color="#cbd5e1", size=11),
        ))
        fig_fi.update_layout(
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#cbd5e1", size=13),
            margin=dict(l=50, r=30, t=60, b=50),
            xaxis_title="Importance Score",
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # ── 4. Technical Details Expander ──
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("⚙️ Model Performance & Technical Details"):
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import confusion_matrix, accuracy_score
        
        # Recreate the exact test split from training to get authentic evaluation metrics
        X = df_encoded.drop('Loan_Status', axis=1)
        y = df_encoded['Loan_Status']
        
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        st.markdown(f'<div style="font-size:1.1rem; color:#a78bfa; font-weight:600; margin-bottom:1rem;">Model Accuracy: {acc*100:.2f}%</div>', unsafe_allow_html=True)
        
        # Plot Confusion Matrix Heatmap
        cm_text = [[str(val) for val in row] for row in cm]
        
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm,
            x=["Predicted Rejected (N)", "Predicted Approved (Y)"],
            y=["Actual Rejected (N)", "Actual Approved (Y)"],
            colorscale=[[0, "#1e1b4b"], [0.5, "#4f46e5"], [1, "#a78bfa"]],
            text=cm_text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#e2e8f0"),
            hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Count: %{z}<extra></extra>",
            showscale=False
        ))
        fig_cm.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#cbd5e1", size=13),
            title_text="Confusion Matrix",
            title_font=dict(color="#c4b5fd", size=15),
            margin=dict(l=50, r=30, t=50, b=30),
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True)
        
        st.markdown("""
        <div style="font-size:0.85rem; color:rgba(203,213,225,0.7); background:rgba(255,255,255,0.03); padding:1rem; border-radius:10px; border:1px solid rgba(255,255,255,0.05);">
        <b>💡 Understanding the Confusion Matrix:</b><br><br>
        • <b>True Positives (Bottom Right):</b> The model correctly predicted loans that were actually approved.<br>
        • <b>True Negatives (Top Left):</b> The model correctly predicted loans that were actually rejected.<br>
        • <b>False Positives (Top Right):</b> The model incorrectly approved loans that were actually rejected (<i>Financial Risk!</i>).<br>
        • <b>False Negatives (Bottom Left):</b> The model incorrectly rejected loans that should have been approved (<i>Lost Opportunity</i>).
        </div>
        """, unsafe_allow_html=True)

# ─── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:rgba(148,163,184,0.4); font-size:0.8rem;">'
    'Built with Streamlit & Scikit-learn · Loan Approval Prediction System'
    '</p>',
    unsafe_allow_html=True,
)