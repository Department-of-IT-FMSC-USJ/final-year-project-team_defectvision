import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
# Robust alignment eka import karagannawa
from core.alignment import orb_homography_align 

# ==========================================================
# 1. Lighting normalization (Enhanced with CLAHE for Mobile)
# ==========================================================
def normalize_lighting(image):
    """
    Normalizes lighting across the image using CLAHE on the 
    Lightness (L) channel. Robust for mobile camera glare.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # TileGridSize poddak wedi kara mobile lighting variations walata
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(12,12))
    l = clahe.apply(l)
    merged = cv2.merge((l, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

# ==========================================================
# 2. Main comparison pipeline
# ==========================================================
def compare_images(
    img1, # Reference Image (Digital)
    img2, # Test Image (Mobile Captured)
    min_area=10, 
    defect_thresh=0.5,
    **kwargs 
):
    """
    Compares images using the robust SIFT alignment from alignment.py.
    """
    # --------------------------------
    # ALIGN THE IMAGES (Using updated SIFT logic)
    # --------------------------------
    try:
        # alignment.py eke thiyena SIFT logic eka mekata pass karanawa
        img2_aligned = orb_homography_align(img1, img2)
    except Exception as e:
        print(f"Alignment failed: {e}. Falling back to resize.")
        img2_aligned = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    # --------------------------------
    # Pre-processing & Lighting normalization
    # --------------------------------
    img1_norm = normalize_lighting(img1)
    img2_norm = normalize_lighting(img2_aligned)

    # Grayscale & Blur
    gray1 = cv2.cvtColor(img1_norm, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2_norm, cv2.COLOR_BGR2GRAY)

    # Gaussian Blur (Increased for mobile noise reduction)
    gray1_blur = cv2.GaussianBlur(gray1, (7, 7), 0)
    gray2_blur = cv2.GaussianBlur(gray2, (7, 7), 0)

    # --------------------------------
    # SSIM difference
    # --------------------------------
    score, diff = ssim(gray1_blur, gray2_blur, full=True)
    diff = (1 - diff) * 255
    diff = diff.astype("uint8")
    
    # Thresholding (Increased slightly to reduce mobile noise artifacts)
    _, ssim_mask = cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)

    # --------------------------------
    # Color difference (LAB Space)
    # --------------------------------
    lab1 = cv2.cvtColor(img1_norm, cv2.COLOR_BGR2LAB)
    lab2 = cv2.cvtColor(img2_norm, cv2.COLOR_BGR2LAB)
    
    _, a1, b1 = cv2.split(lab1)
    _, a2, b2 = cv2.split(lab2)
    
    diff_a = cv2.absdiff(cv2.GaussianBlur(a1, (5,5), 0), cv2.GaussianBlur(a2, (5,5), 0))
    diff_b = cv2.absdiff(cv2.GaussianBlur(b1, (5,5), 0), cv2.GaussianBlur(b2, (5,5), 0))
    
    _, mask_a = cv2.threshold(diff_a, 35, 255, cv2.THRESH_BINARY)
    _, mask_b = cv2.threshold(diff_b, 35, 255, cv2.THRESH_BINARY)
    color_mask = cv2.bitwise_or(mask_a, mask_b)

    # --------------------------------
    # Combine & Morphological Cleaning
    # --------------------------------
    combined = cv2.bitwise_or(ssim_mask, color_mask)

    # Margin removal (1% border noise)
    h, w = combined.shape
    border_mask = np.zeros_like(combined)
    margin_y, margin_x = int(h * 0.02), int(w * 0.02)
    border_mask[margin_y:h-margin_y, margin_x:w-margin_x] = 255
    combined = cv2.bitwise_and(combined, border_mask)

    # Cleaning
    kernel = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    # --------------------------------
    # Contours & Results
    # --------------------------------
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(combined)
    boxes = []

    for c in contours:
        if cv2.contourArea(c) < min_area: continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, w, h))
        cv2.rectangle(filtered, (x, y), (x + w, y + h), 255, -1)

    defect_pixels = np.sum(filtered == 255)
    defect_percentage = (defect_pixels / filtered.size) * 100
    status = "DEFECT" if len(boxes) > 0 else "OK"

    return {
        "diff_map": filtered,
        "defect_percentage": defect_percentage,
        "ssim_score": score,
        "boxes": boxes,
        "defect_count": len(boxes),
        "status": status,
        "aligned_image": img2_aligned 
    }