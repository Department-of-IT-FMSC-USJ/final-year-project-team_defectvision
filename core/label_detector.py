import cv2
import numpy as np

def detect_and_correct_label(image):
    # Image eka resize karanawa processing speed wadi karanna saha noise adu karanna
    h, w = image.shape[:2]
    image_small = cv2.resize(image, (800, int(800 * h / w)))
    
    blur = cv2.GaussianBlur(image_small, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # UPDATED: Broad HSV range for labels in dim/yellow lighting
    # Saturation 0-100 kareth yellowish thiyena white labels capture wenna
    lower_white = np.array([0, 0, 80]) 
    upper_white = np.array([180, 100, 255]) 
    
    mask = cv2.inRange(hsv, lower_white, upper_white)
    
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return image

    c = max(contours, key=cv2.contourArea)
    # Lokuama area ekak natham original image eka yawanawa
    if cv2.contourArea(c) < (image_small.shape[0] * image_small.shape[1] * 0.1):
        return image

    # Scale original points back to high resolution
    x, y, w_box, h_box = cv2.boundingRect(c)
    scale = h / image_small.shape[0]
    
    y1, y2 = int(y * scale), int((y + h_box) * scale)
    x1, x2 = int(x * scale), int((x + w_box) * scale)
    
    return image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]