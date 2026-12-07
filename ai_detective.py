import os
import json
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from drift_detector import analyze_drift

load_dotenv()

def find_corrupted_cohorts(ref_df, prod_df):
    """Yeh function check karta hai ke kharabi kis specific group (cohort) mein chhupi hai."""
    cohort_findings = []
    cat_cols = [c for c in prod_df.select_dtypes(include=["object", "category"]).columns if c in ref_df.columns]
    num_cols = [c for c in prod_df.select_dtypes(include=["number"]).columns if c in ref_df.columns]

    # Har categorical column aur pair ke mutabiq null rates check karein
    if len(cat_cols) >= 2:
        col1, col2 = cat_cols[0], cat_cols[1]
        grouped = prod_df.groupby([col1, col2])[num_cols].apply(lambda g: g.isnull().mean() * 100)
        
        for idx, row in grouped.iterrows():
            for num_col, null_pct in row.items():
                if null_pct > 50.0:  # Agar kisi group mein 50% se zyada nulls hain
                    cohort_findings.append(
                        f"Cohort ({col1}='{idx[0]}', {col2}='{idx[1]}') has {null_pct:.1f}% missing values in '{num_col}'!"
                    )
    return cohort_findings

def run_ai_detective(ref_df, prod_df, drift_report):
    cohort_clues = find_corrupted_cohorts(ref_df, prod_df)
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {
            "cohort_clues": cohort_clues,
            "ai_diagnosis": "⚠️ Error: GROQ_API_KEY .env file mein nahi mili!"
        }

    client = Groq(api_key=api_key)

    prompt = f"""
    You are an expert Lead MLOps & Data Science Detective.
    Analyze the following automated drift report and hidden cohort findings from a production ML pipeline.

    DRIFT REPORT:
    {json.dumps(drift_report, indent=2)}

    HIDDEN COHORT CLUES (Deep Data Slicing):
    {json.dumps(cohort_clues, indent=2)}

    Provide a clear, structured Root-Cause Analysis (RCA) report with these exact 3 sections:
    1. **Root Cause Diagnosis:** Explain in plain, sharp English *why* the pipeline is failing and pinpoint the exact corrupted user segments/columns.
    2. **Business & Model Impact:** Explain how these data bugs are hurting the ML model's decisions.
    3. **Recommended Action Plan:** Give 3 concrete technical steps to clean the data and restore model accuracy.
    """

    models_to_try = ["openai/gpt-oss-120b", "llama-3.1-8b-instant", "qwen/qwen3-32b"]
    response = None
    last_error = None

    for m in models_to_try:
        try:
            response = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2
            )
            break
        except Exception as e:
            last_error = e
            continue

    if response is None:
        return {
            "cohort_clues": cohort_clues,
            "ai_diagnosis": f"⚠️ Groq API Error: {last_error}"
        }

    return {
        "cohort_clues": cohort_clues,
        "ai_diagnosis": response.choices[0].message.content
    }

# Test karne ke liye
if __name__ == "__main__":
    ref = pd.read_csv("data/reference_data.csv")
    prod = pd.read_csv("data/production_data.csv")
    
    report = analyze_drift(ref, prod, model_path="data/loan_model.pkl")
    detective_output = run_ai_detective(ref, prod, report)
    
    print("\n🔍 COHORT CLUES FOUND:")
    print(detective_output["cohort_clues"])
    print("\n🤖 AI DETECTIVE DIAGNOSIS:")
    print(detective_output["ai_diagnosis"])
