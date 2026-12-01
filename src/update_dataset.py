
import pandas as pd

# Load existing dataset
df = pd.read_csv("data/iris.csv")

# Create 10 additional samples
new_data = df.head(10).copy()

feature_columns = [
    col for col in df.columns if col != "target"
]

new_data[feature_columns] = (
    new_data[feature_columns] + 0.01
)

# Add new samples
updated_df = pd.concat(
    [df, new_data],
    ignore_index=True
)

# Save updated dataset
updated_df.to_csv("data/iris.csv", index=False)

print("Dataset updated successfully")
print("New dataset shape:", updated_df.shape)
