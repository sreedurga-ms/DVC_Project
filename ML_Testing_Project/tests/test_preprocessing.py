
import pytest
import numpy as np

from src.preprocessing import preprocess_data

def test_preprocess_data():
    data = [[1, 2], [3, 4]]
    result = preprocess_data(data)

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)

def test_invalid_dimension():
    data = [1, 2, 3]

    with pytest.raises(ValueError):
        preprocess_data(data)

def test_invalid_values():
    data = [[1, float("nan")]]

    with pytest.raises(ValueError):
        preprocess_data(data)
