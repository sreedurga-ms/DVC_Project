
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

iris = load_iris()

X = iris.data
y = iris.target

model = DecisionTreeClassifier()
model.fit(X, y)

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/iris_model.pkl")

print("Model trained successfully")
print("Model saved successfully")
