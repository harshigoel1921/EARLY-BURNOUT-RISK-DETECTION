import streamlit as st
import numpy as np
import pandas as pd
import pickle
import torch
from transformers import BertTokenizer, BertModel

# PAGE CONFIG
st.set_page_config(
    page_title="Burnout Risk Analytics",
    layout="wide"
)

# CSS
st.markdown("""
<style>

    /* Remove top padding */
    .block-container {
        padding-top: 0.5rem;
        padding-left: 0rem;
        padding-right: 0rem;
    }

    /* Hide streamlit footer */
    footer {visibility: hidden;}

    /* HERO SECTION */
    .hero {
        height: 65vh;
        background: linear-gradient(135deg, #1E3A8A, #2563EB);
        color: white;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 0 140px;
        text-align: left;
    }

    .hero h1 {
        font-size: 64px;
        font-weight: 700;
        line-height: 1.2;
    }

    .hero p {
        font-size: 22px;
        margin-top: 25px;
        max-width: 800px;
        opacity: 0.95;
    }

    /* SECTION BASE */
    .section {
        padding: 120px 160px;
    }

    /* LIGHT BACKGROUND */
    .section-light {
    background-color: #FFFFFF;
    }

    /* DARK BACKGROUND */
    .section-dark {
        background-color: #0F172A;
        color: white;
    }

    /* GLASS CARD */
    .glass {
        background: rgba(255, 255, 255, 0.08);
        padding: 40px;
        border-radius: 18px;
        backdrop-filter: blur(8px);
        box-shadow: 0 8px 40px rgba(0,0,0,0.15);
    }

    /* FADE IN */
    .fade-in {
        animation: fadeIn 1.2s ease-in-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* TITLE STYLING */
    .section h2 {
        font-size: 40px;
        margin-bottom: 30px;
    }

    /* FOOTER */
    .footer {
        padding: 60px;
        text-align: center;
        background: #111827;
        color: white;
    }
    /* PROFESSIONAL NAVBAR */
    .main-navbar {
        width: 100%;
        background-color: #111827;
        padding: 18px 140px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        position: sticky;
        top: 0;
        z-index: 999;
    }

    .brand {
        color: white;
        font-size: 18px;
        font-weight: 600;
    }

    .nav-links {
        display: flex;
        gap: 50px;
    }

    .nav-links button {
        background: none;
        border: none;
        color: white;
        font-size: 15px;
        cursor: pointer;
    }

    .nav-links button:hover {
        color: #3B82F6;
    }

    div[data-testid="stButton"] > button {
        background: none !important;
        border: none !important;
        padding: 0 !important;
    }
            /* SOFT GLOBAL BACKGROUND */
    body {
        background-color: #F3F4F6;
    }

    /* Also override Streamlit main background */
    [data-testid="stAppViewContainer"] {
        background-color: #F3F4F6;
    }
    /* Control File Uploader Width */
    [data-testid="stFileUploader"] {
        width: 100% !important;
    }
    [data-testid="stFileUploader"] > div {
        border-radius: 14px !important;
    }
</style>
""", unsafe_allow_html=True)
# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
with open("data/final_burnout_model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------------
# LOAD BERT (CACHED)
# ---------------------------------------------------
@st.cache_resource
def load_bert():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert_model = BertModel.from_pretrained("bert-base-uncased")
    return tokenizer, bert_model

tokenizer, bert_model = load_bert()

def get_bert_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )
    outputs = bert_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()[0]

# ---------------------------------------------------
# PAGE STATE INITIALIZATION (THIS IS IMPORTANT)
# ---------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"
#navbar
st.markdown('<div class="main-navbar">', unsafe_allow_html=True)

col1, col2 = st.columns([3,2])

with col1:
    st.markdown('<div class="brand">Burnout Intelligence</div>', unsafe_allow_html=True)

with col2:
    nav1, nav2, nav3 = st.columns(3)

    with nav1:
        if st.button("Home"):
            st.session_state.page = "Home"

    with nav2:
        if st.button("HR Upload"):
            st.session_state.page = "HR"

    with nav3:
        if st.button("Individual"):
            st.session_state.page = "Individual"

st.markdown('</div>', unsafe_allow_html=True)
#content
if st.session_state.page == "Home":

    # ---------------- HERO ----------------
    st.markdown("""
    <div class="hero fade-in">
        <h1>Early Burnout Risk Detection</h1>
        <p>
        A predictive analytics platform that integrates structured workforce metrics 
        with transformer-based contextual intelligence to identify early burnout 
        trajectories before they escalate into organizational risk.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- SECTION 1 ----------------
    st.markdown("""
    <div class="section section-light fade-in">
        <h2>Workforce Burnout as a Systemic Organizational Risk</h2>
        <p>
        The structure of modern work has evolved rapidly under digital acceleration, 
        remote collaboration ecosystems, and performance-intensive environments. 
        While productivity indicators have improved, cognitive load and emotional 
        strain have intensified across industries. Burnout is no longer a personal 
        wellness issue but a measurable enterprise risk variable that influences 
        retention stability, innovation capacity, team cohesion, and long-term 
        organizational resilience.
        </p>
        <p>
        Organizations often observe the consequences of burnout only after 
        attrition spikes, engagement declines, or performance volatility emerges. 
        The absence of early detection mechanisms results in reactive decision-making 
        rather than strategic workforce resilience planning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- SECTION 2 ----------------
    st.markdown("""
    <div class="section section-dark fade-in">
        <h2>Limitations of Traditional Workforce Analytics</h2>
        <div class="glass">
        <p>
        Conventional HR analytics frameworks rely primarily on structured metrics 
        such as overtime hours, tenure, compensation, and satisfaction surveys. 
        While operationally useful, these indicators often fail to capture the 
        psychological and contextual precursors of burnout.
        </p>
        <p>
        Burnout frequently manifests in subtle language shifts long before 
        quantitative metrics change. Emotional fatigue, cognitive overload, 
        and motivational decline are embedded in linguistic tone, phrasing 
        intensity, and semantic context. Without contextual modeling, these 
        early signals remain analytically invisible.
        </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- SECTION 3 ----------------
    st.markdown("""
    <div class="section section-light fade-in">
        <h2>A Hybrid Predictive Intelligence Framework</h2>
        <p>
        This platform introduces a dual-layer modeling architecture combining 
        structured workforce indicators with high-dimensional contextual embeddings 
        derived from transformer-based language models. By fusing statistical 
        workload patterns with semantic stress representations, the system constructs 
        a multidimensional burnout risk model capable of identifying early-stage 
        cognitive strain.
        </p>
        <p>
        Rather than treating burnout as a binary state, the model evaluates it as a 
        probabilistic trajectory influenced by workload distribution, environmental 
        factors, and contextual emotional signals.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- SECTION 4 ----------------
    st.markdown("""
    <div class="section section-dark fade-in">
        <h2>Transformer-Based Contextual Intelligence</h2>
        <div class="glass">
        <p>
        At the core of the semantic layer lies a transformer architecture capable 
        of bidirectional language understanding. Each employee reflection is 
        transformed into a contextual embedding vector that encodes emotional 
        nuance, semantic intensity, and cognitive stress markers.
        </p>
        <p>
        Unlike keyword-driven sentiment analysis, transformer models interpret 
        meaning within full linguistic context, allowing the system to detect 
        subtle psychological strain patterns that conventional text analytics 
        approaches fail to capture.
        </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- SECTION 5 ----------------
    st.markdown("""
    <div class="section section-light fade-in">
        <h2>Strategic Organizational Impact</h2>
        <p>
        By integrating predictive modeling into workforce analytics, organizations 
        gain the ability to transition from reactive crisis management to proactive 
        resilience planning. Department-level strain clusters can be identified, 
        emerging attrition risks can be anticipated, and executive leadership can 
        monitor longitudinal workforce health metrics through data-driven insight.
        </p>
        <p>
        The objective is not diagnostic classification but strategic decision support. 
        The system provides probabilistic risk insights that inform supportive 
        interventions while preserving ethical deployment standards.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- FOOTER SPACING ----------------
    st.markdown("<br><br>", unsafe_allow_html=True)

# ===================================================
# HR PAGE
# ===================================================
elif st.session_state.page == "HR":
    st.markdown("""
    <div style="
    max-width:1100px;
    margin:30px auto 20px auto;
    padding:20px 20px 20px 20px;
    border-bottom:1px solid #E5E7EB;
    ">
        <h1 style="font-size:40px; margin-bottom:10px;">
            Organizational Burnout Intelligence Dashboard
        </h1>
        <p style="font-size:17px; color:#4B5563; max-width:1200px;">
            Upload workforce data to generate predictive burnout risk insights 
            across departments using hybrid ML and transformer-based contextual modeling.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div style="
    max-width:1200px;
    margin:30px auto;
    background-color:#FFFFFF;
    padding:40px;
    border-radius:18px;
    box-shadow:0 12px 40px rgba(0,0,0,0.08);
    text-align:left;
    ">
        <h3 style="margin-bottom:8px;">Upload Workforce Dataset</h3>
        <p style="color:#6B7280; font-size:14px;">
            Supported format: CSV • Maximum size: 200MB
        </p>
    </div>
    """, unsafe_allow_html=True)
    left, center, right = st.columns([1, 8, 1])

    with center:
        uploaded_file = st.file_uploader(
        "",
        type=["csv"],
        label_visibility="collapsed"
        )
    st.markdown("<br>", unsafe_allow_html=True)
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip()

        df["OverTime"] = df["OverTime"].map({"Yes": 1, "No": 0})
        df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

        if "Sentiment" not in df.columns:
            df["Sentiment"] = 0.0

        features = [
            "Age", "JobSatisfaction", "WorkLifeBalance",
            "OverTime", "MonthlyIncome", "YearsAtCompany",
            "DistanceFromHome", "EnvironmentSatisfaction",
            "Sentiment"
        ]

        X_structured = df[features].apply(pd.to_numeric, errors="coerce").values

        if "Generated_Text" not in df.columns:
            df["Generated_Text"] = "working on assigned tasks"

        bert_embeddings = np.vstack(
            df["Generated_Text"].apply(get_bert_embedding)
        )

        X_final = np.hstack((X_structured, bert_embeddings))
        predictions = model.predict(X_final)
        df["Burnout_Risk"] = predictions

        # ------------------ RESULTS TABLE ------------------
        st.subheader("Employee-Level Burnout Classification")
        # Calculate Risk Metrics
        risk_counts = df["Burnout_Risk"].value_counts()
        total = len(df)

        low = risk_counts.get(0, 0)
        high = risk_counts.get(1, 0)

        high_percent = round((high / total) * 100, 1) if total > 0 else 0

        # ------------------ METRIC CARDS ------------------

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Employees Analyzed", total)
        col2.metric("High Risk Employees", high)
        col3.metric("High Risk Percentage", f"{high_percent}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        # ------------------ WRITTEN EXECUTIVE SUMMARY ------------------

        st.markdown("### Executive Summary")

        st.write(
            f"Out of **{total} employees analyzed**, "
            f"**{high} employees ({high_percent}%)** are categorized as "
            f"**High Burnout Risk**. Immediate workload and engagement review "
            f"is recommended for identified segments."
        )

        st.markdown("<br><br>", unsafe_allow_html=True)

        # ------------------ RISK DISTRIBUTION CHART ------------------

        risk_counts = risk_counts.rename(index={0: "Low Risk", 1: "High Risk"})

        st.subheader("Risk Distribution Overview")
        st.bar_chart(risk_counts)

        st.markdown("<br><br>", unsafe_allow_html=True)

        # ------------------ EMPLOYEE TABLE ------------------

        st.subheader("Employee-Level Classification")

        st.dataframe(
            df[["Age", "JobSatisfaction", "OverTime", "Burnout_Risk"]],
            use_container_width=True
        )

# ===================================================
# INDIVIDUAL PAGE
# ===================================================
elif st.session_state.page == "Individual":

    # Create side margins
    left_space, main_col, right_space = st.columns([1, 8, 1])

    with main_col:

        st.markdown("<h1 style='font-size:36px;'>Individual Burnout Risk Assessment</h1>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        age = st.slider("Age", 18, 60, 30)
        job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
        work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)
        overtime = st.selectbox("OverTime", ["Yes", "No"])
        monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
        years_company = st.slider("Years At Company", 0, 40, 5)
        distance = st.slider("Distance From Home", 1, 50, 10)
        env_sat = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
        sentiment = st.slider("Sentiment Score (-1 to 1)", -1.0, 1.0, 0.2)
        text_input = st.text_area("Work Reflection Text")

        overtime = 1 if overtime == "Yes" else 0

        if st.button("Predict Burnout Risk"):

            structured_input = np.array([[
                age, job_satisfaction, work_life_balance,
                overtime, monthly_income, years_company,
                distance, env_sat, sentiment
            ]])

            bert_embedding = get_bert_embedding(
                text_input if text_input else "working on assigned tasks"
            ).reshape(1, -1)

            final_input = np.hstack((structured_input, bert_embedding))
            prediction = model.predict(final_input)

            st.markdown("<br>", unsafe_allow_html=True)

            if prediction[0] == 1:
                st.error("High Burnout Risk Detected")
            else:
                st.success("Low Burnout Risk")
# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("""
<div class="footer">
Burnout Risk Analytics Platform • ML + BERT Powered • 2026
</div>
""", unsafe_allow_html=True)