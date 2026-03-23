import cv2
import numpy as np

def normalize_plate(plate_img):
    """
    Normalizes a plate image for better OCR accuracy.
    
    Args:
        plate_img: Cropped plate ROI (BGR).
        
    Returns:
        normalized_plate: Binarized and cleaned plate image.
    """
    # Step 1: Resize to standard height
    height, width = plate_img.shape[:2]
    aspect_ratio = width / height
    new_height = 100
    new_width = int(new_height * aspect_ratio)
    plate_img = cv2.resize(plate_img, (new_width, new_height))
    
    # Step 2: Grayscale
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    
    # Step 3: CLAHE (Contrast Enhancement)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Step 4: Blur to remove noise
    gray = cv2.medianBlur(gray, 3)
    cv2.imwrite("anpr/data/plates/debug_gray.png", gray)
    
    # Step 5: Binarization (Otsu is often more robust for plates)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Optional: Clean up small noise with morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # Step 6: Deskew (Basic deskew using minAreaRect)
    coords = np.column_stack(np.where(binary > 0))
    angle = cv2.minAreaRect(coords)[-1]
    
    # minAreaRect angle convention handles rotations differently in OpenCV versions
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
        
    (h, w) = binary.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return rotated

if __name__ == "__main__":
    import sys
    import os
    
    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <plate_image_path>")
        sys.exit(1)
        
    plate_path = sys.argv[1]
    plate_img = cv2.imread(plate_path)
    
    if plate_img is None:
        print(f"Error: Could not read image {plate_path}")
        sys.exit(1)
        
    normalized = normalize_plate(plate_img)
    
    output_path = "anpr/data/plates/normalized_plate.png"
    cv2.imwrite(output_path, normalized)
    print(f"Normalized plate saved to {output_path}")
