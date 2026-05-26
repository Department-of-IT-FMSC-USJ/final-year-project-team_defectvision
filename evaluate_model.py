import pandas as pd
import joblib
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================================
# LOAD DATASET
# ==========================================================
df = pd.read_csv("training_data.csv")

# ==========================================================
# FEATURES
# ==========================================================
X = df[[
    "SSIM Score",
    "Defect Area (%)",
    "Defect Regions"
]]

# ==========================================================
# LABEL COLUMN
# ==========================================================
# Change this if your CSV column name differs
y = df["Inspection Result"]


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================
model = joblib.load(
    "ml/defect_classifier.pkl"
)


# ==========================================================
# PREDICTION + TIME
# ==========================================================
start_time = time.time()

# Numeric predictions (0 / 1)
y_pred_numeric = model.predict(X)

# Convert numeric predictions to labels
y_pred = [
    "DEFECT" if pred == 1 else "OK"
    for pred in y_pred_numeric
]

end_time = time.time()

avg_processing_time = (
    (end_time - start_time) / len(X)
)


# ==========================================================
# METRICS
# ==========================================================
accuracy = accuracy_score(
    y,
    y_pred
)

precision = precision_score(
    y,
    y_pred,
    pos_label="DEFECT"
)

recall = recall_score(
    y,
    y_pred,
    pos_label="DEFECT"
)

f1 = f1_score(
    y,
    y_pred,
    pos_label="DEFECT"
)

cm = confusion_matrix(
    y,
    y_pred,
    labels=["OK", "DEFECT"]
)


# ==========================================================
# PRINT RESULTS
# ==========================================================
print("\n========== MODEL EVALUATION ==========\n")

print(f"Accuracy      : {accuracy*100:.2f}%")

print(f"Precision     : {precision*100:.2f}%")

print(f"Recall        : {recall*100:.2f}%")

print(f"F1 Score      : {f1*100:.2f}%")

print(f"Avg Proc Time : {avg_processing_time:.4f} sec")


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================
report = classification_report(
    y,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(
    report
).transpose()


# ==========================================================
# SAVE CONFUSION MATRIX IMAGE
# ==========================================================
plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["OK", "DEFECT"],
    yticklabels=["OK", "DEFECT"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig(
    "confusion_matrix.png"
)

plt.close()


# ==========================================================
# SAVE METRICS TABLE
# ==========================================================
metrics_df = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Average Processing Time"
    ],

    "Value": [
        f"{accuracy*100:.2f}%",
        f"{precision*100:.2f}%",
        f"{recall*100:.2f}%",
        f"{f1*100:.2f}%",
        f"{avg_processing_time:.4f} sec"
    ]

})


# ==========================================================
# SAVE EXCEL RESULTS
# ==========================================================
with pd.ExcelWriter(
    "evaluation_results.xlsx"
) as writer:

    metrics_df.to_excel(
        writer,
        sheet_name="Metrics",
        index=False
    )

    report_df.to_excel(
        writer,
        sheet_name="Classification Report"
    )

    df.to_excel(
        writer,
        sheet_name="Dataset",
        index=False
    )


# ==========================================================
# SUCCESS MESSAGE
# ==========================================================
print("\nFiles Generated Successfully:")

print("- evaluation_results.xlsx")

print("- confusion_matrix.png")