import pandas as pd
import matplotlib.pyplot as plt

CSV_FILE = "session_data.csv"
CHILD_ID = "child_01"

df = pd.read_csv(CSV_FILE)

# ✅ MUST use copy()
child_df = df[df["Child_ID"] == CHILD_ID].copy()

if child_df.empty:
    print("No data found for this child.")
    exit()

# ✅ Proper datetime + sorting
child_df["Timestamp"] = pd.to_datetime(child_df["Timestamp"])
child_df = child_df.sort_values("Timestamp", ascending=True).reset_index(drop=True)

# ✅ Force numeric
child_df["Average_Engagement"] = pd.to_numeric(
    child_df["Average_Engagement"], errors="coerce"
)

sessions = list(range(1, len(child_df) + 1))
avg_scores = child_df["Average_Engagement"].tolist()

# ---------------- RISK PROGRESSION ----------------
first = child_df["Average_Engagement"].iloc[0]
last = child_df["Average_Engagement"].iloc[-1]

if last - first >= 10:
    progression = "IMPROVING 🟢"
elif first - last >= 10:
    progression = "WORSENING 🔴"
else:
    progression = "STABLE 🟡"


# ---------------- PLOT ----------------
plt.figure(figsize=(8, 5), facecolor="white")

plt.plot(sessions, avg_scores, marker='o')
plt.xlabel("Session Number")
plt.ylabel("Average Engagement (%)")
plt.title(f"Engagement Trend for {CHILD_ID}\nRisk Progression: {progression}")
plt.ylim(0, 100)
plt.grid(True)

# ✅ SAVE FIRST
plt.tight_layout()
plt.savefig(
    f"trend_{CHILD_ID}.png",
    dpi=150,
    facecolor="white",
    bbox_inches="tight"
)

# ✅ THEN SHOW
plt.show()


# ---------------- PRINT SUMMARY ----------------
print("\n===== TREND SUMMARY =====")
print("Child ID:", CHILD_ID)
print("Known Label:", child_df["Known_Label"].iloc[0])
print("Sessions:", len(sessions))
print("First Avg Engagement:", first)
print("Last Avg Engagement:", last)
print("Risk Progression:", progression)


