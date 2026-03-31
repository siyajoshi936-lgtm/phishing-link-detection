# ==============================
# PHISHING DETECTION MODEL TRAINING
# ==============================

import pandas as pd
import json
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ------------------------------
# STEP 1: Load dataset
# ------------------------------
df = pd.read_csv("PhishingData.csv")

# ------------------------------
# STEP 2: Preprocessing
# ------------------------------
df.columns = df.columns.str.strip()
print("\nMissing values:\n", df.isnull().sum())
df.iloc[:, -1] = df.iloc[:, -1].replace(-1, 0)

# ------------------------------
# STEP 3: Feature Extraction
# ------------------------------
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
print("\nNumber of features:", X.shape[1])

# ------------------------------
# STEP 4: Split data
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# STEP 5: Compare all models (unscaled)
# ------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree":        DecisionTreeClassifier(),
    "Random Forest":        RandomForestClassifier(n_estimators=100),
    "SVM":                  SVC(),
    "KNN":                  KNeighborsClassifier(n_neighbors=5)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    yp = model.predict(X_test)
    results.append({
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_test, yp), 4),
        "Precision": round(precision_score(y_test, yp, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, yp, zero_division=0), 4),
        "F1 Score":  round(f1_score(y_test, yp, zero_division=0), 4)
    })

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
print("\n====== MODEL COMPARISON ======")
print(results_df.to_string(index=False))
results_df.to_csv("model_comparison.csv", index=False)
print("\nSaved to model_comparison.csv")

# ------------------------------
# STEP 6: Scale data
# ------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# STEP 7: Hyperparameter Tuning
# ------------------------------
param_grid = {'C': [0.001, 0.01, 0.1, 1, 10, 100]}

grid_search = GridSearchCV(
    LogisticRegression(max_iter=5000),
    param_grid,
    cv=5,
    scoring='recall'
)

grid_search.fit(X_train_scaled, y_train)

print("\nBest C value:", grid_search.best_params_)
print("Best recall score:", grid_search.best_score_)

best_C = grid_search.best_params_['C']

# ------------------------------
# STEP 8: Train final model with best C
# ------------------------------
final_model = LogisticRegression(C=best_C, max_iter=5000)
final_model.fit(X_train_scaled, y_train)

y_pred_final = final_model.predict(X_test_scaled)
print("\nFinal model accuracy:", accuracy_score(y_test, y_pred_final))
print(classification_report(y_test, y_pred_final))

# ------------------------------
# STEP 9: Export weights and scaler
# ------------------------------
weights = final_model.coef_[0]
bias = final_model.intercept_[0]
feature_names = list(X.columns)

model_data = {
    "weights": dict(zip(feature_names, weights.tolist())),
    "bias": bias
}

scaler_data = {
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "feature_names": feature_names
}

with open("model_weights.json", "w") as f:
    json.dump(model_data, f, indent=2)

with open("scaler.json", "w") as f:
    json.dump(scaler_data, f, indent=2)

print("\nSaved model_weights.json and scaler.json")

# ------------------------------
# STEP 10: Random Forest feature importance
# ------------------------------
rf_model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
rf_model.fit(X_train, y_train)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, rf_model.predict(X_test)))

feature_importances = dict(zip(feature_names, rf_model.feature_importances_.tolist()))
sorted_features = dict(sorted(feature_importances.items(), key=lambda x: x[1], reverse=True))

with open("rf_features.json", "w") as f:
    json.dump(sorted_features, f, indent=2)

print("\nTop 10 most important features:")
for i, (feat, imp) in enumerate(sorted_features.items()):
    if i >= 10: break
    print(f"  {feat}: {imp:.4f}")

print("\nSaved to rf_features.json")