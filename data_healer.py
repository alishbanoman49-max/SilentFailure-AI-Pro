import pandas as pd
import numpy as np
import joblib
from difflib import get_close_matches

def heal_production_data(ref_df, prod_df, model_path=None):
    healed_df = prod_df.copy()
    healing_logs = []
    common_cols = [col for col in prod_df.columns if col in ref_df.columns]

    for col in common_cols:
        # 1. Categorical Columns Fix (Unseen categories / Typos)
        if not pd.api.types.is_numeric_dtype(ref_df[col]):
            ref_cats = list(ref_df[col].dropna().unique())
            prod_cats = list(healed_df[col].dropna().unique())
            unseen = [c for c in prod_cats if c not in ref_cats]

            for bad_cat in unseen:
                # Close match dhoondhein (e.g., LHR_City -> Lahore) warna mode use karein
                matches = get_close_matches(str(bad_cat), [str(x) for x in ref_cats], n=1, cutoff=0.3)
                replacement = matches[0] if matches else ref_df[col].mode()[0]
                healed_df[col] = healed_df[col].replace(bad_cat, replacement)
                healing_logs.append(f"Mapped unseen category '{bad_cat}' -> '{replacement}' in '{col}'")

            # Missing categorical values ko mode se bharein
            if healed_df[col].isnull().sum() > 0:
                mode_val = ref_df[col].mode()[0]
                healed_df[col] = healed_df[col].fillna(mode_val)
                healing_logs.append(f"Filled missing values in '{col}' with mode ('{mode_val}')")

        # 2. Numerical Columns Fix (Nulls + Mean Shift Alignment)
        else:
            # Pehle missing values ko reference median se bharein
            if healed_df[col].isnull().sum() > 0:
                ref_median = ref_df[col].median()
                null_count = healed_df[col].isnull().sum()
                healed_df[col] = healed_df[col].fillna(ref_median)
                healing_logs.append(f"Imputed {null_count} missing values in '{col}' using reference median ({ref_median:.2f})")

            # Agar mean bohot zyada shift ho gaya hai (>10%), to distribution align karein
            ref_mean = ref_df[col].mean()
            prod_mean = healed_df[col].mean()
            if ref_mean != 0 and abs(prod_mean - ref_mean) / abs(ref_mean) > 0.10:
                shift_amount = ref_mean - prod_mean
                healed_df[col] = (healed_df[col] + shift_amount).clip(ref_df[col].min(), ref_df[col].max())
                if pd.api.types.is_integer_dtype(ref_df[col]):
                    healed_df[col] = healed_df[col].round().astype(int)
                healing_logs.append(f"Re-aligned '{col}' distribution by shifting +{shift_amount:.1f} to match reference scale")

    # 3. Model Recovery Check (Agar .pkl model diya gaya ho)
    recovery_metrics = None
    if model_path:
        try:
            model, model_features = joblib.load(model_path)
            
            ref_X = pd.get_dummies(ref_df[common_cols]).reindex(columns=model_features, fill_value=0)
            broken_X = pd.get_dummies(prod_df[common_cols].fillna(0)).reindex(columns=model_features, fill_value=0)
            healed_X = pd.get_dummies(healed_df[common_cols]).reindex(columns=model_features, fill_value=0)

            ref_rate = model.predict(ref_X).mean() * 100
            broken_rate = model.predict(broken_X).mean() * 100
            healed_rate = model.predict(healed_X).mean() * 100

            recovery_metrics = {
                "baseline_rate": round(ref_rate, 2),
                "corrupted_rate": round(broken_rate, 2),
                "healed_rate": round(healed_rate, 2)
            }
        except Exception as e:
            recovery_metrics = {"error": str(e)}

    # 4. Auto-Generate Reusable Python Fix Script
    fix_script = f'''# Auto-Generated Data Remediation Pipeline by SilentFailure AI
import pandas as pd
import numpy as np

def clean_incoming_batch(df, ref_df):
    df = df.copy()
    # Automated Healing Steps Applied:
{chr(10).join([f"    # - {log}" for log in healing_logs])}
    for col in df.columns:
        if col in ref_df.columns:
            if pd.api.types.is_numeric_dtype(ref_df[col]):
                df[col] = df[col].fillna(ref_df[col].median())
            else:
                valid_cats = set(ref_df[col].dropna().unique())
                mode_val = ref_df[col].mode()[0]
                df[col] = df[col].apply(lambda x: x if x in valid_cats else mode_val)
    return df
'''

    return {
        "healed_df": healed_df,
        "healing_logs": healing_logs,
        "recovery_metrics": recovery_metrics,
        "fix_script": fix_script
    }

# Test karne ke liye
if __name__ == "__main__":
    ref = pd.read_csv("data/reference_data.csv")
    prod = pd.read_csv("data/production_data.csv")

    result = heal_production_data(ref, prod, model_path="data/loan_model.pkl")

    print("\n🛠️ HEALING ACTIONS TAKEN:")
    for log in result["healing_logs"]:
        print("  ✅", log)

    print("\n📈 MODEL PREDICTION RECOVERY:")
    print(result["recovery_metrics"])
