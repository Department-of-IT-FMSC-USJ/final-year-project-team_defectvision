import cv2
import numpy as np

# ==========================================================
# ROBUST SIFT ALIGNMENT (With Resize & Validation)
# ==========================================================
def orb_homography_align(reference_img, target_img):
    """
    Upgraded alignment logic using SIFT to handle mobile distortions.
    """
    # 1. Image dimensions & Resize (Stable matching wenuwen)
    h_ref, w_ref = reference_img.shape[:2]
    target_resized = cv2.resize(target_img, (w_ref, h_ref))
    
    ref_gray = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    tgt_gray = cv2.cvtColor(target_resized, cv2.COLOR_BGR2GRAY)

    # Histogram Equalization for lighting balance
    ref_gray = cv2.equalizeHist(ref_gray)
    tgt_gray = cv2.equalizeHist(tgt_gray)

    # 2. SIFT Feature Detection
    sift = cv2.SIFT_create(nfeatures=5000)
    kp1, des1 = sift.detectAndCompute(ref_gray, None)
    kp2, des2 = sift.detectAndCompute(tgt_gray, None)

    if des1 is None or des2 is None:
        return target_resized

    # 3. FLANN Matcher (More accurate than BFMatcher)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)

    # Ratio test
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]

    if len(good) > 15:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # RANSAC filter outliers
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        
        if H is not None:
            # Perspective warping
            aligned = cv2.warpPerspective(target_resized, H, (w_ref, h_ref))
            if aligned is not None and np.sum(aligned) > 0:
                return aligned

    # Fallback: Resize only (Avoids black image)
    return target_resized

# ==========================================================
# DEBUG VISUALIZATION (Streamlit App eka meka import karanawa)
# ==========================================================
def visualize_orb_matches(reference_img, target_img):
    """
    Visualizes feature matches. Streamlit calls this to show the matching points.
    """
    h_ref, w_ref = reference_img.shape[:2]
    target_resized = cv2.resize(target_img, (w_ref, h_ref))
    
    ref_gray = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    tgt_gray = cv2.cvtColor(target_resized, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=1000)
    kp1, des1 = sift.detectAndCompute(ref_gray, None)
    kp2, des2 = sift.detectAndCompute(tgt_gray, None)

    if des1 is None or des2 is None:
        return None

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    good = sorted(good, key=lambda x: x.distance)[:40]

    return cv2.drawMatches(
        reference_img, kp1, target_resized, kp2, good, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

# ==========================================================
# ECC ALIGNMENT (Optional fallback)
# ==========================================================
def ecc_align(reference, target):
    try:
        ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        tgt_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        _, warp_matrix = cv2.findTransformECC(
            ref_gray, tgt_gray, warp_matrix, cv2.MOTION_AFFINE, 
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.001)
        )
        return cv2.warpAffine(target, warp_matrix, (w_ref, h_ref))
    except:
        return target