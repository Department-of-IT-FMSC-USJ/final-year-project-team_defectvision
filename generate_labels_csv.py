import os
import pandas as pd

# ======================================================
# DATASET PATH
# ======================================================

TEST_FOLDER = "dataset/test"

# ======================================================
# READ TEST IMAGES
# ======================================================

files = []

for filename in os.listdir(TEST_FOLDER):

    if filename.lower().endswith((
        ".jpg",
        ".jpeg",
        ".png"
    )):

        # Default label
        label = "OK"

        # Auto defect detection from filename
        if "defect" in filename.lower():
            label = "DEFECT"

        files.append({
            "filename": filename,
            "label": label
        })

# ======================================================
# CREATE DATAFRAME
# ======================================================

df = pd.DataFrame(files)

# ======================================================
# SAVE CSV
# ======================================================

output_path = "dataset/labels.csv"

df.to_csv(
    output_path,
    index=False
)

print(f"labels.csv created at: {output_path}")