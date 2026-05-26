from pdf2image import convert_from_path
import numpy as np
import cv2
import os


def pdf_to_image(pdf_path, dpi=300, page_number=0):
    """
    Converts a PDF file to an OpenCV image.

    Parameters:
        pdf_path (str): Path to PDF file
        dpi (int): Resolution for conversion
        page_number (int): Page index to extract (default = first page)

    Returns:
        OpenCV image (BGR format)
    """

    # ---------------------------------------------------
    # Option 1: Use environment variable if defined
    # ---------------------------------------------------
    poppler_path = os.environ.get("POPPLER_PATH")

    # ---------------------------------------------------
    # Option 2: Fallback location
    # ---------------------------------------------------
    if poppler_path is None:
        poppler_path = r"C:\Users\Lenovo\Downloads\poppler\Library\bin"

    try:
        pages = convert_from_path(
            pdf_path,
            dpi=dpi,
            poppler_path=poppler_path
        )

    except Exception as e:
        raise RuntimeError(
            f"PDF conversion failed. Check Poppler installation.\nError: {e}"
        )

    if len(pages) == 0:
        raise ValueError("No pages found in PDF.")

    if page_number >= len(pages):
        raise IndexError(
            f"Requested page {page_number}, but PDF has only {len(pages)} pages."
        )

    pil_image = pages[page_number]

    # ---------------------------------------------------
    # Convert PIL → OpenCV
    # ---------------------------------------------------
    image = np.array(pil_image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # ---------------------------------------------------
    # Resize if extremely large (performance protection)
    # ---------------------------------------------------
    max_dim = 2000
    h, w = image.shape[:2]

    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, None, fx=scale, fy=scale)

    # ---------------------------------------------------
    # Light sharpening (improves text comparison)
    # ---------------------------------------------------
    kernel = np.array([
        [0, -1, 0],
        [-1, 5,-1],
        [0, -1, 0]
    ])

    image = cv2.filter2D(image, -1, kernel)

    return image