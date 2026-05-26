import cv2
import csv
import os
from core.compare import compare_images

# ---------------------------------
# Evaluation dataset
# ---------------------------------
SAMPLES_DIR = "samples"

# CSV output
OUTPUT_FILE = "evaluation_results.csv"

# ---------------------------------
# Load digital reference
# ---------------------------------
digital_path = os.path.join(SAMPLES_DIR, "digital.png")
digital_img = cv2.imread(digital_path)

if digital_img is None:
    raise FileNotFoundError("Digital reference image not found.")

# ---------------------------------
# CSV setup
# ---------------------------------
with open(OUTPUT_FILE, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Sample Name",
        "SSIM Score",
        "Defect Area (%)",
        "Defect Regions",
        "Inspection Result"
    ])

    # ---------------------------------
    # Iterate printed samples
    # ---------------------------------
    for filename in os.listdir(SAMPLES_DIR):
        if filename.startswith("printed"):
            printed_path = os.path.join(SAMPLES_DIR, filename)
            printed_img = cv2.imread(printed_path)

            if printed_img is None:
                continue

            result = compare_images(digital_img, printed_img)

            writer.writerow([
                filename,
                f"{result['ssim_score']:.4f}",
                f"{result['defect_percentage']:.2f}",
                result["defect_count"],
                result["status"]
            ])

print("Evaluation completed. Results saved to evaluation_results.csv")
