
import joblib
import numpy as np

def predict(model, data):
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError("Input must be a 2D array")

    return model.predict(data)
