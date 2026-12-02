"""
Iris Dataset: Machine Learning + Power BI
----------------------------------------
1) Put your Kaggle iris.csv beside this script.
2) Install requirements: pip install -r requirements.txt
3) Run: python iris_analysis.py

The script creates CSV files in the output/ folder for Power BI.
"""

from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------- 1. Load data ----------
csv_path = BASE_DIR / "iris.csv"
if not csv_path.exists():
    print("ERROR: iris.csv was not found.")
    print("Download the Iris CSV from Kaggle and place it beside iris_analysis.py.")
    sys.exit(1)

df = pd.read_csv(csv_path)
df.columns = [str(col).strip() for col in df.columns]

# Remove common unnecessary index columns, if present.
df = df.loc[:, ~df.columns.str.match(r"^(Id|ID|Unnamed: 0)$", case=False)]

# Find the target column. Kaggle versions commonly use Species or species.
target_candidates = [c for c in df.columns if c.lower() in ("species", "variety", "class", "target")]
if not target_candidates:
    print("ERROR: Could not find the target column.")
    print("Expected a column named Species, variety, class, or target.")
    print("Columns found:", list(df.columns))
    sys.exit(1)
target_col = target_candidates[0]

# Use numeric columns as model features.
feature_cols = df.select_dtypes(include="number").columns.tolist()
if not feature_cols:
    print("ERROR: No numeric feature columns were found.")
    sys.exit(1)

# Remove rows with missing target values.
df = df.dropna(subset=[target_col]).copy()
df[target_col] = df[target_col].astype(str).str.strip()

# ---------- 2. Basic cleaning ----------
for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep only rows with at least one valid feature; imputer handles remaining missing values.
df = df.dropna(subset=feature_cols, how="all").copy()

clean_path = OUTPUT_DIR / "iris_cleaned.csv"
df.to_csv(clean_path, index=False)

print("\n========== DATA OVERVIEW ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("\nFirst five rows:")
print(df.head())
print("\nMissing values:")
print(df.isna().sum())
print("\nSpecies counts:")
print(df[target_col].value_counts())

# ---------- 3. Summary data for Power BI ----------
summary = (
    df.groupby(target_col)[feature_cols]
      .agg(["mean", "min", "max", "std"])
)
summary.columns = [f"{feature}_{stat}" for feature, stat in summary.columns]
summary = summary.reset_index().rename(columns={target_col: "Species"})
summary.to_csv(OUTPUT_DIR / "iris_summary.csv", index=False)

# ---------- 4. Train/test split and model ----------
X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy:.2%}")
print("\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# ---------- 5. Export row-level predictions ----------
results = X_test.copy()
results.insert(0, "Actual_Species", y_test.values)
results["Predicted_Species"] = predictions
results["Correct_Prediction"] = (
    results["Actual_Species"] == results["Predicted_Species"]
)
results["Model_Accuracy"] = accuracy

# Add class probabilities, useful for confidence analysis in Power BI.
classifier = model.named_steps["classifier"]
probabilities = model.predict_proba(model.named_steps["scaler"].transform(
    model.named_steps["imputer"].transform(X_test)
))
for index, species in enumerate(classifier.classes_):
    safe_name = str(species).replace(" ", "_")
    results[f"Probability_{safe_name}"] = probabilities[:, index]

results.to_csv(OUTPUT_DIR / "iris_predictions.csv", index=False)

# Feature importance from Random Forest.
importance = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": classifier.feature_importances_
}).sort_values("Importance", ascending=False)
importance.to_csv(OUTPUT_DIR / "iris_feature_importance.csv", index=False)

# Model metrics table for Power BI.
metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Training Rows", "Testing Rows"],
    "Value": [accuracy, len(X_train), len(X_test)]
})
metrics.to_csv(OUTPUT_DIR / "iris_model_metrics.csv", index=False)

print("\nDone! CSV files were saved in:", OUTPUT_DIR)
print("Import the CSV files from the output folder into Power BI.")
