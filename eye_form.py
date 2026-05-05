"""
Eye Opening Formula Demonstration File
This file explains how eye opening is calculated in the fatigue detection project.
"""

import numpy as np

def calculate_eye_opening(points):
    """
    Calculates normalized eye opening using eye landmark points.
    points → array of 16 eye landmark coordinates (x, y)

    Formula:
    Eye Opening = (sum of vertical distances) / (2 * horizontal width)
    """

    
    A = np.linalg.norm(points[15] - points[1])
    B = np.linalg.norm(points[14] - points[2])
    C = np.linalg.norm(points[13] - points[3])
    D = np.linalg.norm(points[12] - points[4])
    E = np.linalg.norm(points[11] - points[5])
    F = np.linalg.norm(points[10] - points[6])
    G = np.linalg.norm(points[9]  - points[7])

    
    H = np.linalg.norm(points[0] - points[8])

    eye_opening = (A + B + C + D + E + F + G) / (2 * H)

    return eye_opening


if __name__ == "__main__":

    sample_points = np.random.rand(16, 2) * 100

    value = calculate_eye_opening(sample_points)

    print("Sample Eye Opening Value:", round(value, 3))
    print("Higher value → eye open")
    print("Lower value → eye closed / fatigue risk")