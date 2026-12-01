
import numpy as np

def preprocess_data(data):
    data = np.array(data, dtype=float)

    if data.ndim != 2:
        raise ValueError("Input must be a 2D array")

    if not np.isfinite(data).all():
        raise ValueError("Input contains invalid values")

    return data
