
import mlflow
import mlflow.sklearn
import pandas as pd
import joblib
import os

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Set MLflow experiment
mlflow.set_experiment("Iris_Classification")

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Start MLflow experiment run
with mlflow.start_run():

    # Define model parameters
    model = DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    )

    # Log parameters
    mlflow.log_param("model", "Decision Tree")
    mlflow.log_param("max_depth", 3)
    mlflow.log_param("test_size", 0.2)

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    # Log metric
    mlflow.log_metric("accuracy", accuracy)

    # Create artifacts folder
    os.makedirs("artifacts", exist_ok=True)

    # Save trained model
    joblib.dump(model, "artifacts/iris_model.pkl")

    # Save classification report
    report = classification_report(y_test, predictions)

    with open("artifacts/report.txt", "w") as f:
        f.write(report)

    # Log artifacts
    mlflow.log_artifact("artifacts/iris_model.pkl")
    mlflow.log_artifact("artifacts/report.txt")

    print("MLflow Experiment Completed Successfully")
    print("Accuracy:", accuracy)
    print("Parameters and artifacts logged successfully")

