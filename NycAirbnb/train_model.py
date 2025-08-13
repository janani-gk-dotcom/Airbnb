import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Load data
df = pd.read_csv("/Users/jananicharan/Downloads/AB_NYC_2019.csv")

# Clean data
df = df.drop(columns=["id", "name", "host_id", "last_review", "reviews_per_month", "latitude", "longitude"])
df = df.dropna(subset=["host_name"])
df = df[(df['price'] > 0) & (df['price'] < 1000)]
df["popularity"] = df["number_of_reviews"]

# Features
categorical_features = ["neighbourhood_group", "neighbourhood", "room_type"]
numeric_features = ["minimum_nights"]

# Preprocessor
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("num", "passthrough", numeric_features)
])

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=42))
])

X = df[categorical_features + numeric_features]
y = df["price"]
pipeline.fit(X, y)

# Save model and metadata
joblib.dump(pipeline, "model.pkl")
df[["neighbourhood_group", "neighbourhood", "room_type", "host_name", "popularity"]].to_csv("meta_data.csv", index=False)

print("Model and metadata saved successfully.")
import sklearn
print(sklearn.__version__)
