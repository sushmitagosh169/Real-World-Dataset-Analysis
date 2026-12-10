"""
Real-World Dataset Analysis Project
Dataset: Diabetes dataset included with scikit-learn.
Run: python diabetes_analysis.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    os.makedirs("charts", exist_ok=True)

    # Load the real-world learning dataset
    dataset = load_diabetes(as_frame=True)
    df = dataset.frame.copy()

    # Separate input features and target
    X = df.drop(columns="target")
    y = df["target"]

    # Data quality checks
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    # Exploratory data analysis
    correlations = (
        df.corr(numeric_only=True)["target"]
        .drop("target")
        .sort_values(key=lambda values: values.abs(), ascending=False)
    )

    plt.figure(figsize=(8, 5))
    plt.hist(y, bins=18, edgecolor="black")
    plt.title("Distribution of One-Year Disease Progression")
    plt.xlabel("Target value (dataset scale)")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig("charts/target_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(df["bmi"], y, alpha=0.65)
    plt.title("BMI Feature vs. One-Year Disease Progression")
    plt.xlabel("BMI (standardized feature)")
    plt.ylabel("Target value")
    plt.tight_layout()
    plt.savefig("charts/bmi_vs_target.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    correlations.sort_values().plot(kind="barh")
    plt.title("Correlation of Features with Target")
    plt.xlabel("Pearson correlation")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("charts/feature_correlations.png", dpi=180)
    plt.close()

    # Train and evaluate a baseline regression model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    print("REAL-WORLD DATASET ANALYSIS")
    print("---------------------------")
    print(f"Records: {len(df)}")
    print(f"Input features: {X.shape[1]}")
    print(f"Missing values: {missing_total}")
    print(f"Duplicate rows: {duplicate_rows}")
    print("\nTop correlations with target:")
    print(correlations.head(5).to_string())
    print("\nLinear Regression test results:")
    print(f"R-squared: {r2:.3f}")
    print(f"MAE:       {mae:.2f}")
    print(f"RMSE:      {rmse:.2f}")
    print("\nCharts saved in the charts/ folder.")
    print("Note: This is an educational analysis, not a medical tool.")


if __name__ == "__main__":
    main()
