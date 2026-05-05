"""
Blink Detection Module
This module analyzes eye opening values to detect blinks
and compute blink rate from dataset values.
"""

import pandas as pd


def load_eye_data(file="dataset_csv.csv"):
    """Load dataset safely"""
    try:
        df = pd.read_csv(file)
        return df["Average_Eye_Opening"].values
    except Exception as e:
        print("Error loading dataset:", e)
        return []


def detect_blinks(values, threshold=0.55):
    """
    Detect blink events.
    A blink is counted when eye opening goes below threshold
    and then rises again.
    """
    blinks = 0
    below = False

    for v in values:
        if v < threshold and not below:
            below = True
        elif v >= threshold and below:
            blinks += 1
            below = False

    return blinks


def compute_blink_rate(blinks, duration_seconds=30):
    """Return blink rate per minute"""
    if duration_seconds == 0:
        return 0
    return (blinks / duration_seconds) * 60


def analyze_blink_pattern(values):
    """Print blink analysis report"""
    blinks = detect_blinks(values)
    rate = compute_blink_rate(blinks)

    print("\n---- BLINK ANALYSIS ----")
    print("Total Blinks Detected:", blinks)
    print("Blink Rate (per minute):", round(rate, 2))

    if rate < 10:
        print("Low blink rate → Possible fatigue or screen strain")
    elif rate < 20:
        print("Normal blink rate")
    else:
        print("High blink rate → Possible irritation")


if __name__ == "__main__":
    eye_values = load_eye_data()
    if len(eye_values) > 0:
        analyze_blink_pattern(eye_values)