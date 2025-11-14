# Full corrected script: Decision Tree on UCI Bank Marketing (bank-additional-full)##task3
# Copy/paste and run in one cell.
# Requirements: pandas, scikit-learn, matplotlib, requests, joblib
# If using Colab, you can run:
#   !pip install -U scikit-learn pandas matplotlib requests joblib

import os
import io
import zipfile
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score, roc_curve

# -----------------------
# 1) Download & load dataset
# -----------------------
zip_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
print("Downloading dataset from UCI...")
r = requests.get(zip_url)
r.raise_for_status()

z = zipfile.ZipFile(io.BytesIO(r.content))
print("Files in zip:", z.namelist())

# choose the CSV (full or smaller)
csv_path = "bank-additional/bank-additional-full.csv"
if csv_path not in z.namelist():
    csv_path = "bank-additional/bank-additional.csv"

with z.open(csv_path) as f:
    df = pd.read_csv(f, sep=';')

print("Loaded dataframe shape:", df.shape)
print("Columns:", df.columns.tolist())

# -----------------------
# 2) Quick EDA & target
# -----------------------
# Target variable is 'y' (yes/no) — convert to 0/1
df['y'] = df['y'].map({'yes': 1, 'no': 0})
print("\nTarget distribution (counts):")
print(df['y'].value_counts())
print("\nTarget distribution (proportions):")
print(df['y'].value_counts(normalize=True))

# -----------------------
# 3) Prepare features / preprocessing
# -----------------------
# Remove 'duration' as recommended by dataset authors (leaks information).
if 'duration' in df.columns:
    df = df.drop(columns=['duration'])

X = df.drop(columns=['y'])
y = df['y']

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

print("\nNumeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# ColumnTransformer: scale numeric, OneHotEncode categorical
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ],
    remainder='drop'
)

# -----------------------
# 4) Train/test split and Pipeline
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

clf = Pipeline(steps=[
    ("preproc", preprocessor),
    ("tree", DecisionTreeClassifier(random_state=42, max_depth=6, min_samples_leaf=20))
])

print("\nTraining Decision Tree (this may take a moment)...")
clf.fit(X_train, y_train)

# -----------------------
# 5) Evaluation
# -----------------------
y_pred = clf.predict(X_test)
y_pred_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf.named_steps['tree'], "predict_proba") else None

acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred, digits=4))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)

# ROC AUC (optional — requires predict_proba)
if y_pred_proba is not None:
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC AUC: {auc:.4f}")

# 5-fold CV accuracy
cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy', n_jobs=-1)
print("5-fold CV accuracy: mean={:.4f}, std={:.4f}".format(cv_scores.mean(), cv_scores.std()))

# -----------------------
# 6) Feature names after preprocessing & feature importances
# -----------------------
# Get transformed feature names
num_names = numeric_cols

ohe = clf.named_steps['preproc'].named_transformers_['cat']
try:
    # sklearn >= 1.0
    cat_names = ohe.get_feature_names_out(categorical_cols).tolist()
except Exception:
    # fallback: expand categories manually
    cat_names = []
    for col in categorical_cols:
        cats = X[col].astype(str).unique().tolist()
        cat_names += [f"{col}_{c}" for c in cats]

feature_names = num_names + cat_names

tree = clf.named_steps['tree']
importances = tree.feature_importances_
# pair and sort
fi = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
print("\nTop 15 feature importances:")
for name, imp in fi[:15]:
    print(f"  {name}: {imp:.4f}")

# -----------------------
# 7) Plot a truncated tree for readability
# -----------------------
plt.figure(figsize=(20,10))
plot_tree(tree, feature_names=feature_names, class_names=['no','yes'],
          filled=True, rounded=True, max_depth=3, fontsize=8)
plt.title("Decision Tree (truncated to max_depth=3)")
plt.show()

# -----------------------
# 8) Optional: ROC curve plot (if probabilities available)
# -----------------------
if y_pred_proba is not None:
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'ROC AUC = {auc:.4f}')
    plt.plot([0,1],[0,1],'--', linewidth=0.7)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    plt.show()

# -----------------------
# 9) Save the trained pipeline
# -----------------------
os.makedirs("models", exist_ok=True)
model_path = "models/decision_tree_bank_marketing.pkl"
joblib.dump(clf, model_path)
print(f"\nSaved trained pipeline to {model_path}")

# -----------------------
# 10) Notes
# -----------------------
print("""
Notes:
- 'duration' was removed because it leaks information not known before the interaction ends.
- The tree hyperparameters (max_depth=6, min_samples_leaf=20) are simple regularization choices.
- For improved performance: try RandomForest / XGBoost, class_weight='balanced', or hyperparameter tuning (GridSearchCV).
- Consider resampling (SMOTE/undersampling) if you need to improve recall on the minority class.
""")