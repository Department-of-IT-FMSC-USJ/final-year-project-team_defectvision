import os
import cv2
import pandas as pd

from core.compare import compare_images

# ======================================================
# PATHS
# ======================================================

REFERENCE_FOLDER = "dataset/reference"
TEST_FOLDER = "dataset/test"
LABELS_CSV = "dataset/labels.csv"

# ======================================================
# LOAD LABELS
# ======================================================

labels_df = pd.read_csv(LABELS_CSV)

training_data = []

# ======================================================
# PROCESS TEST IMAGES
# ======================================================

for _, row in labels_df.iterrows():

    test_filename = row["filename"]

    label = row["label"]

    # ==================================================
    # MATCH REFERENCE IMAGE
    # ==================================================

    base_name = test_filename.replace("_defect", "")

    reference_path = os.path.join(
        REFERENCE_FOLDER,
        base_name
    )

    test_path = os.path.join(
        TEST_FOLDER,
        test_filename
    )

    # ==================================================
    # CHECK FILES
    # ==================================================

    if not os.path.exists(reference_path):
        print(f"Reference not found: {base_name}")
        continue

    if not os.path.exists(test_path):
        print(f"Test image not found: {test_filename}")
        continue

    # ==================================================
    # LOAD IMAGES
    # ==================================================

    img1 = cv2.imread(reference_path)

    img2 = cv2.imread(test_path)

    if img1 is None or img2 is None:
        print(f"Error loading: {test_filename}")
        continue

    # ==================================================
    # COMPARE IMAGES
    # ======================================================

    result = compare_images(
        img1,
        img2
    )

    # ==================================================
    # SAVE FEATURES
    # ======================================================

    training_data.append({

        "SSIM Score": result["ssim_score"],

        "Defect Area (%)": result["defect_percentage"],

        "Defect Regions": result["defect_count"],

        "Inspection Result": label
    })

    print(f"Processed: {test_filename}")

# ======================================================
# SAVE CSV
# ======================================================

df = pd.DataFrame(training_data)

df.to_csv(
    "training_data.csv",
    index=False
)

print("training_data.csv created successfully")