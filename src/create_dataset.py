
import pandas as pd
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()

# Convert dataset into DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target

# Save dataset
df.to_csv("data/iris.csv", index=False)

print("Dataset created successfully")
print("Dataset shape:", df.shape)
