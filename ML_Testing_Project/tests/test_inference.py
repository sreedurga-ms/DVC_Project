
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from src.inference import predict

def test_model_prediction():
    X = np.array([[1, 2], [2, 3], [5, 6], [6, 7]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)

    result = predict(model, [[1, 2]])

    assert result[0] == 0

def test_prediction_shape():
    X = np.array([[1, 2], [2, 3], [5, 6], [6, 7]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)

    result = predict(model, [[1, 2], [5, 6]])

    assert len(result) == 2
