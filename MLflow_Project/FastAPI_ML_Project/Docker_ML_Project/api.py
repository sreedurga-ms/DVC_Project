
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Docker ML Prediction API")

model = joblib.load("models/iris_model.pkl")

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "Docker ML API is running successfully"}

@app.post("/predict")
def predict(data: IrisInput):
    values = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = int(model.predict(values)[0])

    flowers = ["setosa", "versicolor", "virginica"]

    return {
        "prediction": prediction,
        "flower_name": flowers[prediction]
    }
