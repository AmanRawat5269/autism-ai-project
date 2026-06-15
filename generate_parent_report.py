#it is the last step to do. it generate a reopt for parent. In report folder the pdf will be genrtae

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
import pandas as pd
from datetime import datetime
import os

# ---------------- CONFIG ----------------
CSV_FILE = "session_data.csv"
CHILD_ID = "child_01"
GRAPH_IMAGE = f"trend_{CHILD_ID}.png"
OUTPUT_DIR = "reports"
# --------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load latest session for child
df = pd.read_csv(CSV_FILE)
child_df = df[df["Child_ID"] == CHILD_ID].sort_values("Timestamp")

if child_df.empty:
    print("No data for this child.")
    exit()

latest = child_df.iloc[-1]

# Extract values
avg_score = latest["Average_Engagement"]
risk = latest["ASD_Risk_Level"]
llm_score = latest.get("LLM_Behavioral_Score", avg_score)
date = latest["Timestamp"]

# -------- Simple explanation logic --------
if risk == "LOW":
    explanation = (
        "The child maintained attention for most of the session. "
        "Engagement was stable and responsive, which is encouraging."
    )
elif risk == "MODERATE":
    explanation = (
        "The child showed mixed attention. At times engagement dropped, "
        "but there were also periods of focus."
    )
else:
    explanation = (
        "The child showed frequent attention loss during the session. "
        "This may suggest challenges in sustained engagement."
    )

# -------- Create PDF --------
filename = f"{OUTPUT_DIR}/{CHILD_ID}_report.pdf"
c = canvas.Canvas(filename, pagesize=A4)

# Title
c.setFont("Helvetica-Bold", 18)
c.drawString(2 * cm, 28 * cm, "Child Engagement Screening Report")

# Basic info
c.setFont("Helvetica", 11)
c.drawString(2 * cm, 26.5 * cm, f"Child ID: {CHILD_ID}")
c.drawString(2 * cm, 25.8 * cm, f"Session Date: {date}")

# Scores
c.setFont("Helvetica-Bold", 13)
c.drawString(2 * cm, 24.5 * cm, "Session Summary")

c.setFont("Helvetica", 12)
c.drawString(2 * cm, 23.7 * cm, f"Engagement Score: {avg_score} / 100")
c.drawString(2 * cm, 23.0 * cm, f"Behavioral Score (LLM): {llm_score} / 100")
c.drawString(2 * cm, 22.3 * cm, f"Attention Risk Level: {risk}")

# Explanation
c.setFont("Helvetica-Bold", 13)
c.drawString(2 * cm, 21.2 * cm, "What this means")

c.setFont("Helvetica", 11)
text = c.beginText(2 * cm, 20.5 * cm)
text.textLine(explanation)
c.drawText(text)

# Graph
if os.path.exists(GRAPH_IMAGE):
    c.drawImage(GRAPH_IMAGE, 2 * cm, 10 * cm, width=16 * cm, height=8 * cm)

# Disclaimer
c.setFont("Helvetica-Oblique", 9)
c.drawString(
    2 * cm,
    2.5 * cm,
    "Disclaimer: This report is a screening aid and not a medical diagnosis."
)

c.save()

print(f"✅ Parent report generated: {filename}")
