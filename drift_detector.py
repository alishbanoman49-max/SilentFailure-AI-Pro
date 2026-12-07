import pandas as pd
import numpy as np
import joblib
from scipy.stats import ks_2samp

def analyze_drift(ref_df, prod_df, model_path=None):
    report = {
        "summary": {
            "ref_rows": len(ref_df),
            "prod_rows": len(prod_df),
            "drifted_columns_count": 0,
            "overall_status": "Healthy"
        },
        "column_issues": [],
        "model_impact": None
    }

    # Sirf common feature columns check karein (target column agar ref mein ho to hata dein)
    common_cols = [col for col in prod_df.columns if col in ref_df.columns]

    for col in common_cols:
        issues = []
        
        # 1. Missing Values (Null) Check
        ref_null_pct = (ref_df[col].isnull().mean()) * 100
        prod_null_pct = (prod_df[col].isnull().mean()) * 100
        null_diff = prod_null_pct - ref_null_pct

        if null_diff > 5.0:  # Agar 5% se zyada nulls barh jayein
            issues.append(f"Null spike detected: jumped from {ref_null_pct:.1f}% to {prod_null_pct:.1f}%")

        # 2. Numerical Columns Check (KS-Test + Mean Shift)
        if pd.api.types.is_numeric_dtype(ref_df[col]):
            ref_clean = ref_df[col].dropna()
            prod_clean = prod_df[col].dropna()

            if len(prod_clean) > 0:
                stat, p_value = ks_2samp(ref_clean, prod_clean)
                ref_mean = ref_clean.mean()
                prod_mean = prod_clean.mean()

                if p_value < 0.05:  # Statistical drift detected
                    issues.append(
                        f"Distribution drift (KS p-val={p_value:.4f}): Mean shifted from {ref_mean:.1f} to {prod_mean:.1f}"
                    )

        # 3. Categorical Columns Check (Unseen Categories)
        else:
            ref_cats = set(ref_df[col].dropna().unique())
            prod_cats = set(prod_df[col].dropna().unique())
            unseen_cats = prod_cats - ref_cats

            if unseen_cats:
                issues.append(f"New/Unseen categories found: {list(unseen_cats)}")

        if issues:
            report["column_issues"].append({
                "column": col,
                "problems": issues
            })

    # Overall Status Update
    drifted_count = len(report["column_issues"])
    report["summary"]["drifted_columns_count"] = drifted_count
    if drifted_count > 0:
        report["summary"]["overall_status"] = "Critical Drift Detected"

    # 4. Model Prediction Drift Check (Agar .pkl model diya gaya ho)
    if model_path:
        try:
            model, model_features = joblib.load(model_path)
            
            # Data ko model ke format (One-Hot Encoding) mein laayein
            ref_X = pd.get_dummies(ref_df[common_cols]).reindex(columns=model_features, fill_value=0)
            prod_X = pd.get_dummies(prod_df[common_cols].fillna(0)).reindex(columns=model_features, fill_value=0)

            ref_preds = model.predict(ref_X)
            prod_preds = model.predict(prod_X)

            ref_approval_rate = ref_preds.mean() * 100
            prod_approval_rate = prod_preds.mean() * 100

            report["model_impact"] = {
                "ref_positive_rate": round(ref_approval_rate, 2),
                "prod_positive_rate": round(prod_approval_rate, 2),
                "shift": round(prod_approval_rate - ref_approval_rate, 2)
            }
        except Exception as e:
            report["model_impact"] = {"error": str(e)}

    return report

# Test karne ke liye
if __name__ == "__main__":
    ref = pd.read_csv("data/reference_data.csv")
    prod = pd.read_csv("data/production_data.csv")
    
    result = analyze_drift(ref, prod, model_path="data/loan_model.pkl")
    
    import json
    print(json.dumps(result, indent=2))
