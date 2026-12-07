import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

os.makedirs("data", exist_ok=True)
np.random.seed(42)

def generate_datasets():
    n_samples = 2000

    # 1. Reference (Training) Data Banayein
    cities = np.random.choice(["Lahore", "Karachi", "Islamabad", "Faisalabad"], n_samples, p=[0.35, 0.35, 0.2, 0.1])
    devices = np.random.choice(["Android", "iOS", "Web"], n_samples, p=[0.6, 0.25, 0.15])
    age = np.random.normal(35, 8, n_samples).clip(18, 70).astype(int)
    income = np.random.normal(85000, 25000, n_samples).clip(20000, 300000).round(2)
    credit_score = np.random.normal(680, 60, n_samples).clip(300, 850).astype(int)

    # Target variable: Loan Approved (1) ya Rejected (0)
    loan_approved = ((income > 70000) & (credit_score > 640)).astype(int)

    ref_df = pd.DataFrame({
        "city": cities,
        "device": devices,
        "age": age,
        "income": income,
        "credit_score": credit_score,
        "loan_approved": loan_approved
    })

    # 2. Aik Simple ML Model Train karke Save Karein (.pkl)
    X = pd.get_dummies(ref_df.drop(columns=["loan_approved"]), drop_first=True)
    y = ref_df["loan_approved"]
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    joblib.dump((model, list(X.columns)), "data/loan_model.pkl")

    # 3. Production Data Banayein (With Realistic Silent Bugs!)
    prod_df = ref_df.copy().sample(1000, random_state=99).reset_index(drop=True)

    # BUG 1 (Cohort Null Spike): Karachi ke Android users ki income API bug ki wajah se NULL ho gayi
    bug1_mask = (prod_df["city"] == "Karachi") & (prod_df["device"] == "Android")
    prod_df.loc[bug1_mask, "income"] = np.nan

    # BUG 2 (Covariate/Distribution Drift): Credit score calculation change hone se scores gir gaye
    prod_df["credit_score"] = (prod_df["credit_score"] - 95).clip(300, 850)

    # BUG 3 (Unseen Category / Typo): Kuch entries mein "Lahore" ki jagah "LHR_City" aane laga
    typo_indices = prod_df[prod_df["city"] == "Lahore"].sample(frac=0.3, random_state=42).index
    prod_df.loc[typo_indices, "city"] = "LHR_City"

    # Files save karein (Production data mein ground truth label nahi hota)
    ref_df.to_csv("data/reference_data.csv", index=False)
    prod_df.drop(columns=["loan_approved"]).to_csv("data/production_data.csv", index=False)

    print("✅ Success! 3 files 'data/' folder mein ban gayi hain:")
    print("   1. data/reference_data.csv")
    print("   2. data/production_data.csv (with 3 silent production bugs)")
    print("   3. data/loan_model.pkl")

if __name__ == "__main__":
    generate_datasets()
