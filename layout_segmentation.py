import cv2
import numpy as np


def extract_labels_from_layout(image):

    # --------------------------------
    # Blur to reduce PDF noise
    # --------------------------------
    blur = cv2.GaussianBlur(image, (3, 3), 0)

    # --------------------------------
    # Convert to HSV
    # --------------------------------
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # --------------------------------
    # Detect red borders
    # --------------------------------
    lower_red1 = np.array([0, 60, 60])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 60, 60])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = cv2.bitwise_or(mask1, mask2)

    # --------------------------------
    # Strengthen thin borders
    # --------------------------------
    kernel = np.ones((5,5), np.uint8)

    red_mask = cv2.dilate(red_mask, kernel, iterations=2)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # --------------------------------
    # Detect contours
    # --------------------------------
    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for cnt in contours:

        x, y, w, h = cv2.boundingRect(cnt)

        area = w * h

        candidates.append((area, x, y, w, h))

    # --------------------------------
    # Keep only largest boxes
    # --------------------------------
    candidates = sorted(candidates, reverse=True)

    # keep 6 largest labels
    candidates = candidates[:6]

    # --------------------------------
    # Sort properly (top to bottom)
    # --------------------------------
    candidates = sorted(candidates, key=lambda c: (c[2], c[1]))

    labels = []

    for (_, x, y, w, h) in candidates:

        label = image[y:y+h, x:x+w]

        margin = 6

        if h > margin*2 and w > margin*2:
            label = label[margin:-margin, margin:-margin]

        labels.append(label)

    return labels