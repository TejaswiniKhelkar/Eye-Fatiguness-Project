"""
Visualization Helper Module
This module creates graphs for eye opening analysis.
"""

import matplotlib.pyplot as plt
import pandas as pd


def load_data(file="dataset_csv.csv"):
    """Load dataset for plotting"""
    try:
        df = pd.read_csv(file)
        return df
    except Exception as e:
        print("Error:", e)
        return None


def plot_time_series(df):
    """Plot eye opening over frames"""
    plt.figure(figsize=(8, 4))
    plt.plot(df["Average_Eye_Opening"])
    plt.title("Eye Opening Over Time")
    plt.xlabel("Frames")
    plt.ylabel("Eye Opening")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_histogram(df):
    """Plot distribution of eye opening values"""
    plt.figure(figsize=(6, 4))
    plt.hist(df["Average_Eye_Opening"], bins=25)
    plt.title("Distribution of Eye Opening")
    plt.xlabel("Eye Opening")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    data = load_data()
    if data is not None:
        plot_time_series(data)
        plot_histogram(data)