"""
Fatigue Analysis Module
This module analyzes eye opening dataset and prints a fatigue report.
"""

import pandas as pd


def load_dataset(path="dataset_csv.csv"):
    """Load dataset safely"""
    try:
        df = pd.read_csv(path)
        if df.empty:
            print("Dataset is empty.")
            return None
        return df
    except Exception as e:
        print("Error loading dataset:", e)
        return None


def calculate_statistics(df):
    """Return useful dataset statistics"""
    stats = {
        "mean": df["Average_Eye_Opening"].mean(),
        "min": df["Average_Eye_Opening"].min(),
        "max": df["Average_Eye_Opening"].max(),
        "std": df["Average_Eye_Opening"].std()
    }
    return stats


def classify_fatigue(value):
    """Classify fatigue level"""
    if value > 0.70:
        return "NORMAL"
    elif value > 0.55:
        return "MILD FATIGUE"
    else:
        return "HIGH FATIGUE"


def print_report(stats):
    """Print formatted fatigue report"""
    status = classify_fatigue(stats["mean"])

    print("\n---- FATIGUE REPORT ----")
    print(f"Average Eye Opening: {stats['mean']:.3f}")
    print(f"Minimum Value: {stats['min']:.3f}")
    print(f"Maximum Value: {stats['max']:.3f}")
    print(f"Standard Deviation: {stats['std']:.3f}")
    print("Detected Status:", status)


if __name__ == "__main__":
    dataset = load_dataset()
    if dataset is not None:
        stats = calculate_statistics(dataset)
        print_report(stats)