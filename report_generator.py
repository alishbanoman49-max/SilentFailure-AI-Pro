from fpdf import FPDF
from datetime import datetime

def clean_text_for_pdf(text):
    """PDF mein special characters/emojis ki wajah se error rokne ke liye saaf text banata hai."""
    replacements = {
        "—": "-", "–": "-", "’": "'", "‘": "'",
        "“": '"', "”": '"', "•": "*", "‑": "-", " ": " "
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "ignore").decode("latin-1")

def create_audit_pdf(drift_report, cohort_clues, ai_diagnosis, healing_logs, recovery_metrics):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Arial", "B", 18)
    pdf.set_text_color(20, 50, 100)
    pdf.cell(0, 10, "SilentFailure AI - ML Pipeline Audit Report", ln=True, align="C")

    pdf.set_font("Arial", "I", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(5)

    # 1. Summary Section
    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 8, "1. Pipeline Health Summary", ln=True)
    pdf.set_font("Arial", "", 11)
    summary = drift_report["summary"]
    pdf.cell(0, 7, f"- Overall Status: {summary['overall_status']}", ln=True)
    pdf.cell(0, 7, f"- Reference Rows: {summary['ref_rows']} | Production Rows: {summary['prod_rows']}", ln=True)
    pdf.cell(0, 7, f"- Drifted Columns Detected: {summary['drifted_columns_count']}", ln=True)

    if recovery_metrics and "baseline_rate" in recovery_metrics:
        pdf.cell(
            0, 7,
            f"- Model Prediction Rate: Baseline={recovery_metrics['baseline_rate']}% | "
            f"Corrupted={recovery_metrics['corrupted_rate']}% | Healed={recovery_metrics['healed_rate']}%",
            ln=True
        )
    pdf.ln(4)

    # 2. Hidden Cohort Clues
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "2. Deep Cohort Slicing Findings", ln=True)
    pdf.set_font("Arial", "", 10)
    if cohort_clues:
        for clue in cohort_clues:
            pdf.multi_cell(0, 6, clean_text_for_pdf(f"* {clue}"))
    else:
        pdf.cell(0, 6, "No severe isolated cohort anomalies found.", ln=True)
    pdf.ln(4)

    # 3. Automated Healing Actions
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "3. Automated Data Healing Actions", ln=True)
    pdf.set_font("Arial", "", 10)
    if healing_logs:
        for log in healing_logs:
            pdf.multi_cell(0, 6, clean_text_for_pdf(f"[FIXED] {log}"))
    else:
        pdf.cell(0, 6, "No healing actions were required.", ln=True)
    pdf.ln(4)

    # 4. AI Root-Cause Analysis
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "4. AI Detective Root-Cause Diagnosis", ln=True)
    pdf.set_font("Arial", "", 10)
    clean_ai_text = clean_text_for_pdf(ai_diagnosis.replace("#", "").replace("**", ""))
    pdf.multi_cell(0, 6, clean_ai_text)

    # PyFPDF 1.7.2 ke mutabiq bytes return karein
    return pdf.output(dest="S").encode("latin-1")

# Test karne ke liye
if __name__ == "__main__":
    sample_report = {"summary": {"overall_status": "Critical", "ref_rows": 2000, "prod_rows": 1000, "drifted_columns_count": 3}}
    pdf_bytes = create_audit_pdf(sample_report, ["Test Clue"], "Test AI Diagnosis", ["Test Fix"], {"baseline_rate": 52.9, "corrupted_rate": 11.4, "healed_rate": 59.5})
    with open("data/test_report.pdf", "wb") as f:
        f.write(pdf_bytes)
    print("✅ PDF successfully generated: data/test_report.pdf")
