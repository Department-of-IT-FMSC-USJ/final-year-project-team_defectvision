import cv2
from core.compare import compare_images

img1 = cv2.imread("samples/digital.png")
img2 = cv2.imread("samples/printed.png")

if img1 is None or img2 is None:
    raise FileNotFoundError("Sample images not found. Check samples/ folder and filenames.")

result = compare_images(img1, img2)

print("SSIM:", result["ssim_score"])
print("Defect %:", result["defect_percentage"])
