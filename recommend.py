import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_csv.csv", encoding="latin1")

latest_value = df["Average_Eye_Opening"].tail(30).mean()

if latest_value > 0.40:
    risk_level = "NORMAL (DAILY USE)"
    recommendation = "Your eyes are normal for daily screen usage."
elif latest_value > 0.30:
    risk_level = "MILD FATIGUE RISK"
    recommendation = "Take a short break, blink consciously, and hydrate."
else:
    risk_level = "HIGH FATIGUE RISK"
    recommendation = "High fatigue detected. Please rest your eyes immediately."

print("\n--- FATIGUE ANALYSIS REPORT ---")
print("Average Eye Opening (last 30 frames):", round(latest_value, 3))
print("Risk Level:", risk_level)
print("Recommendation:", recommendation)

