
import numpy as np


def calculate_angle(a, b, c):
    """
    Calculate the angle formed by three points.

    Args:
        a: First point (x, y)
        b: Middle point (x, y)
        c: Third point (x, y)

    Returns:
        Angle in degrees (0 to 180).
    """

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    # Vectors from the middle point
    ba = a - b
    bc = c - b

    # Calculate vector lengths
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return 0.0

    # Cosine of the angle
    cosine_angle = np.dot(ba, bc) / denominator

    # Avoid numerical errors
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    # Convert radians to degrees
    angle = np.degrees(np.arccos(cosine_angle))

    return float(angle)
