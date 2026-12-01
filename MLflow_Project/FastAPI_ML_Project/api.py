
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from sklearn.datasets import load_iris

# Create FastAPI application
app = FastAPI(title="Iris Prediction API")

# Load trained model
model = joblib.load("models/iris_model.pkl")

# Load flower names
iris = load_iris()
class_names = iris.target_names

# Define input format
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Home endpoint
@app.get("/")
def home():
    return {"message": "Iris ML API is running successfully"}

# Prediction endpoint
@app.post("/predict")
def predict(data: IrisInput):

    input_data = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])

    prediction = model.predict(input_data)

    return {
        "prediction": int(prediction[0]),
        "flower_name": str(class_names[prediction[0]])
    }
