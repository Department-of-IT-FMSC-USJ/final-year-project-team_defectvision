import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ======================================================
# LOAD DATA
# ======================================================

df = pd.read_csv("training_data.csv")

# ======================================================
# FEATURES
# ======================================================

X = df[[
    "SSIM Score",
    "Defect Area (%)",
    "Defect Regions"
]]

# ======================================================
# LABELS
# ======================================================

y = df["Inspection Result"]

# ======================================================
# CONVERT LABELS
# ======================================================

y = y.map({
    "OK": 0,
    "DEFECT": 1
})

# ======================================================
# TRAIN TEST SPLIT
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================================
# RANDOM FOREST MODEL
# ======================================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# ======================================================
# TRAIN
# ======================================================

model.fit(
    X_train,
    y_train
)

# ======================================================
# PREDICT
# ======================================================

y_pred = model.predict(X_test)

# ======================================================
# RESULTS
# ======================================================

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print(
    confusion_matrix(y_test, y_pred)
)

print(
    classification_report(y_test, y_pred)
)

# ======================================================
# SAVE MODEL
# ======================================================

joblib.dump(
    model,
    "ml/defect_classifier.pkl"
)

print("Model trained and saved.")