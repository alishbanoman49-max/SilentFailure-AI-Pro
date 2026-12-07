import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import tempfile
from groq import Groq
from dotenv import load_dotenv

from drift_detector import analyze_drift
from ai_detective import run_ai_detective
from data_healer import heal_production_data
from report_generator import create_audit_pdf
from corruptor import generate_datasets
if not os.path.exists("data/reference_data.csv"):
    generate_datasets()

load_dotenv()

st.set_page_config(page_title="SilentFailure AI Pro", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.topbar {
    background: linear-gradient(90deg, #111827 0%, #1e1b4b 100%);
    padding: 1.2rem 1.8rem;
    border-radius: 12px;
    border: 1px solid #2e3748;
    margin-bottom: 1.5rem;
}
.brand-title { font-size: 1.6rem; font-weight: 800; color: #ffffff; }
.kpi-box {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
}
.kpi-head { color: #94a3b8; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; }
.kpi-num { font-size: 1.8rem; font-weight: 800; color: #f8fafc; margin: 0.3rem 0; }
.pill-red { background: rgba(239, 68, 68, 0.15); color: #f87171; padding: 2px 8px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; }
.pill-green { background: rgba(16, 185, 129, 0.15); color: #34d399; padding: 2px 8px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; }
.pill-amber { background: rgba(245, 158, 11, 0.15); color: #fbbf24; padding: 2px 8px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="topbar"><div class="brand-title">⚡ SilentFailure AI Pro</div><div style="color:#94a3b8; font-size:0.88rem;">Autonomous ML Data Observability, Cohort Root-Cause Agent & Self-Healing Engine</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🎛️ Pipeline Controls")
    mode = st.radio("Data Source", ["Demo Environment (Loan ML)", "Upload Custom Dataset"])
    ref_df, prod_df, model_path = None, None, None

    if mode == "Demo Environment (Loan ML)":
        if os.path.exists("data/reference_data.csv") and os.path.exists("data/production_data.csv"):
            ref_df = pd.read_csv("data/reference_data.csv")
            prod_df = pd.read_csv("data/production_data.csv")
            if os.path.exists("data/loan_model.pkl"):
                model_path = "data/loan_model.pkl"
            st.caption("🟢 Connected: Demo Dataset & Model")
        else:
            st.error("Run python corruptor.py first.")
    else:
        r_file = st.file_uploader("Baseline CSV", type=["csv"])
        p_file = st.file_uploader("Production CSV", type=["csv"])
        m_file = st.file_uploader("Model (.pkl) [Optional]", type=["pkl", "joblib"])
        if r_file and p_file:
            ref_df = pd.read_csv(r_file)
            prod_df = pd.read_csv(p_file)
            if m_file:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
                    tmp.write(m_file.read())
                    model_path = tmp.name

    st.divider()
    run_audit = st.button("🚀 Run Full Diagnostic Audit", type="primary", use_container_width=True)

if ref_df is not None and prod_df is not None and run_audit:
    with st.spinner("Running statistical drift checks, cohort slicing & AI RCA..."):
        drift_rep = analyze_drift(ref_df, prod_df, model_path=model_path)
        det_out = run_ai_detective(ref_df, prod_df, drift_rep)
        heal_out = heal_production_data(ref_df, prod_df, model_path=model_path)
        st.session_state["saas_data"] = {
            "drift": drift_rep, "det": det_out, "heal": heal_out, "ref": ref_df, "prod": prod_df
        }

if "saas_data" in st.session_state:
    d = st.session_state["saas_data"]
    drift, det, heal = d["drift"], d["det"], d["heal"]
    ref_data, prod_data, healed_data = d["ref"], d["prod"], heal["healed_df"]
    rec = heal.get("recovery_metrics")

    total_cols = len([c for c in prod_data.columns if c in ref_data.columns])
    drifted_cols = drift["summary"]["drifted_columns_count"]
    health_score = max(0, int(((total_cols - drifted_cols) / max(1, total_cols)) * 100))

    c1, c2, c3, c4 = st.columns(4)
    badge = '<span class="pill-red">CRITICAL DRIFT</span>' if drifted_cols > 0 else '<span class="pill-green">HEALTHY</span>'
    c1.markdown(f'<div class="kpi-box"><div class="kpi-head">Data Health Score</div><div class="kpi-num">{health_score}%</div>{badge}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi-box"><div class="kpi-head">Corrupted Features</div><div class="kpi-num">{drifted_cols} / {total_cols}</div><span class="pill-amber">KS-Test p &lt; 0.05</span></div>', unsafe_allow_html=True)

    if rec and "baseline_rate" in rec:
        drop = round(rec["corrupted_rate"] - rec["baseline_rate"], 1)
        gain = round(rec["healed_rate"] - rec["corrupted_rate"], 1)
        c3.markdown(f'<div class="kpi-box"><div class="kpi-head">Corrupted Model Rate</div><div class="kpi-num">{rec["corrupted_rate"]}%</div><span class="pill-red">▼ {abs(drop)}% vs Baseline</span></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="kpi-box"><div class="kpi-head">Post-Healing Model Rate</div><div class="kpi-num">{rec["healed_rate"]}%</div><span class="pill-green">▲ +{gain}% Restored</span></div>', unsafe_allow_html=True)

    st.write("")
    t1, t2, t3, t4, t5 = st.tabs([
        "📌 Executive Overview",
        "📊 Distribution Lab",
        "🔬 Cohort Slicer",
        "🧠 AI Root-Cause Agent",
        "📦 Export & AI Copilot"
    ])

    with t1:
        ca, cb = st.columns([1.3, 1.7])
        with ca:
            st.markdown("#### 🛡️ Pipeline Integrity")
            fig_d = go.Figure(data=[go.Pie(
                labels=["Healthy", "Drifted"],
                values=[max(0, total_cols - drifted_cols), drifted_cols],
                hole=0.68,
                marker_colors=["#10b981", "#ef4444"],
                textinfo="none"
            )])
            fig_d.add_annotation(text=f"<b>{health_score}%</b><br>Healthy", x=0.5, y=0.5, font_size=18, showarrow=False)
            fig_d.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_d, use_container_width=True)

        with cb:
            st.markdown("#### 📈 Model Stability Recovery")
            if rec and "baseline_rate" in rec:
                rdf = pd.DataFrame({
                    "Stage": ["1. Baseline", "2. Corrupted", "3. Auto-Healed"],
                    "Rate (%)": [rec["baseline_rate"], rec["corrupted_rate"], rec["healed_rate"]]
                })
                fig_b = px.bar(rdf, x="Stage", y="Rate (%)", color="Stage", text="Rate (%)", color_discrete_sequence=["#6366f1", "#ef4444", "#10b981"])
                fig_b.update_traces(texttemplate='%{text}%', textposition='outside')
                fig_b.update_layout(height=280, margin=dict(t=20, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)", showlegend=False, yaxis_range=[0, 80])
                st.plotly_chart(fig_b, use_container_width=True)

        ac, fc = st.columns(2)
        with ac:
            for item in drift["column_issues"]:
                st.error(f"**`{item['column']}`** — {'; '.join(item['problems'])}")
        with fc:
            for log in heal["healing_logs"]:
                st.success(f"**FIXED** — {log}")

    with t2:
        cols = [c for c in prod_data.columns if c in ref_data.columns]
        sel_col = st.selectbox("Select Feature:", cols)
        dfs = [
            pd.DataFrame({sel_col: ref_data[sel_col], "Stage": "1. Baseline"}),
            pd.DataFrame({sel_col: prod_data[sel_col], "Stage": "2. Corrupted"}),
            pd.DataFrame({sel_col: healed_data[sel_col], "Stage": "3. Healed"})
        ]
        comp_df = pd.concat(dfs)
        bmode = "overlay" if pd.api.types.is_numeric_dtype(ref_data[sel_col]) else "group"
        fig = px.histogram(comp_df, x=sel_col, color="Stage", barmode=bmode, opacity=0.68, color_discrete_map={"1. Baseline": "#6366f1", "2. Corrupted": "#ef4444", "3. Healed": "#10b981"})
        fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with t3:
        cat_cols = list(prod_data.select_dtypes(include=["object", "category"]).columns)
        num_cols = list(prod_data.select_dtypes(include=["number"]).columns)
        if cat_cols and num_cols:
            s1, s2 = st.columns(2)
            scol = s1.selectbox("Group By:", cat_cols)
            ncol = s2.selectbox("Metric:", num_cols)
            sdf = prod_data.groupby(scol).agg(
                Rows=(ncol, "size"),
                Missing_Pct=(ncol, lambda x: round(x.isnull().mean()*100, 1)),
                Mean_Val=(ncol, lambda x: round(x.mean(), 2))
            ).reset_index()
            g1, g2 = st.columns([1.6, 1])
            with g1:
                figs = px.bar(sdf, x=scol, y="Missing_Pct", color="Missing_Pct", color_continuous_scale="Reds")
                figs.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(figs, use_container_width=True)
            with g2:
                st.dataframe(sdf, use_container_width=True, height=320)

    with t4:
        for clue in det["cohort_clues"]:
            st.error(f"🎯 **Isolated Failure Cohort:** {clue}")
        st.markdown(det["ai_diagnosis"])

    with t5:
        b1, b2, b3 = st.columns(3)
        b1.download_button("📄 Download Healed CSV", healed_data.to_csv(index=False).encode("utf-8"), "healed_data.csv", "text/csv", use_container_width=True)
        b2.download_button("🐍 Download Fix Script (.py)", heal["fix_script"], "remediation_pipeline.py", "text/x-python", use_container_width=True)
        pdf_b = create_audit_pdf(drift, det["cohort_clues"], det["ai_diagnosis"], heal["healing_logs"], rec)
        b3.download_button("📑 Download Executive PDF", pdf_b, "SilentFailure_Audit.pdf", "application/pdf", use_container_width=True)

        st.divider()
        uq = st.text_input("💬 Ask AI Observability Copilot a question:")
        if uq:
            if os.getenv("GROQ_API_KEY"):
                with st.spinner("Analyzing..."):
                    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
                    ans = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[{"role": "user", "content": f"Context: {det['ai_diagnosis']}\nQuestion: {uq}"}]
                    )
                    st.info(ans.choices[0].message.content)
            else:
                st.warning("⚠️ GROQ_API_KEY not found in environment variables.")

else:
    st.info("👈 Click '🚀 Run Full Diagnostic Audit' in the sidebar to inspect the live ML pipeline.")
