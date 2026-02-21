# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

import pickle
import json


# ----------------------------- 
# Load Data
# -----------------------------
df = pd.read_csv("/content/CarPrice_Assignment.csv")
df.head()


# -----------------------------
# Data Cleaning & Feature Engineering
# -----------------------------
df['brand'] = df['CarName'].apply(lambda x: x.split(' ')[0].lower())

df['brand'] = df['brand'].replace({
    'vw': 'volkswagen',
    'vokswagen': 'volkswagen',
    'porcshce': 'porsche',
    'toyouta': 'toyota',
    'maxda': 'mazda',
    'alfa-romero': 'alfa-romeo',
    'nissan': 'nissan'
})

df.head()


# -----------------------------
# Exploratory Data Analysis (EDA)
# -----------------------------

# Price Distribution
plt.figure(figsize=(7,4))
sns.histplot(df['price'], bins=30, kde=True, color="skyblue")
plt.title("Car Price Distribution")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(12,6))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=True, fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Key Feature Scatterplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.scatterplot(x="horsepower", y="price", data=df, ax=axes[0], color="tomato")
axes[0].set_title("Horsepower vs Price")

sns.scatterplot(x="enginesize", y="price", data=df, ax=axes[1], color="green")
axes[1].set_title("Engine Size vs Price")

sns.scatterplot(x="curbweight", y="price", data=df, ax=axes[2], color="purple")
axes[2].set_title("Curb Weight vs Price")

plt.tight_layout()
plt.show()


# -----------------------------
# Train / Test Split
# -----------------------------
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=4
)

print("Train Shape:", X_train.shape, " Test Shape:", X_test.shape)


# -----------------------------
# Preprocessing
# -----------------------------
categorical_cols = X.select_dtypes(include=["object"]).columns
numeric_cols = X.select_dtypes(include=[np.number]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)


# -----------------------------
# Model Training
# -----------------------------
best_model = RandomForestRegressor(
    random_state=42,
    n_estimators=200
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', best_model)
])

pipeline.fit(X_train, y_train)

print("Model trained successfully!")


# -----------------------------
# Model Evaluation
# -----------------------------
y_pred = pipeline.predict(X_test)

print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))


# Comparison Table
comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10))


# -----------------------------
# Prediction Example
# -----------------------------
sample = X.iloc[[0]]
predicted_price = pipeline.predict(sample)

print("Predicted Price for first car:", predicted_price[0])
print("Actual Price:", y.iloc[0])
