# Real-World Dataset Analysis Project

## Project overview
This project explores the Diabetes dataset distributed with **scikit-learn**. It demonstrates a complete beginner-friendly data-analysis workflow: dataset loading, data-quality checks, exploratory data analysis (EDA), visualizations, and a baseline Linear Regression model.

## Dataset
- Source: scikit-learn Diabetes dataset
- Records: 442
- Input features: 10
- Target: a quantitative measure of disease progression one year after baseline measurements
- The supplied feature values are standardized.

The dataset is loaded directly through `sklearn.datasets.load_diabetes`, so a separate CSV download is not required.

## Project structure
```text
Real_World_Dataset_Analysis_GitHub/
├── diabetes_analysis.py
├── README.md
├── requirements.txt
├── Real_World_Dataset_Analysis_Project.docx
└── charts/
    ├── target_distribution.png
    ├── bmi_vs_target.png
    └── feature_correlations.png
```

## How to run
1. Install Python 3.9 or later.
2. Open a terminal in this project folder.
3. (Optional) Create and activate a virtual environment.
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the analysis:
   ```bash
   python diabetes_analysis.py
   ```

The program prints data-quality checks, correlations, and regression metrics. It also creates/updates the three charts in the `charts/` folder.

## Methods used
- Data inspection: missing values and duplicate-row checks
- Exploratory analysis: descriptive statistics and Pearson correlations
- Visualizations: target distribution, BMI vs. target scatter plot, and feature-correlation bar chart
- Model: Linear Regression
- Evaluation: train/test split (80/20, `random_state=42`), R-squared, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE)

## Important note
This is an educational demonstration using a small dataset. Correlation does not establish causation. The model is not intended for diagnosis, treatment, or any medical decision.

## Author
Not specified.
