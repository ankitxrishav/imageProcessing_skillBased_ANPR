import cv2
from detection import detect_plate
from ocr import predict_characters
from postprocess import postprocess_text
import re

def run_anpr(image_input):
    """
    New Deep Learning ANPR pipeline: YOLOv8 -> EasyOCR
    
    Args:
        image_input: Either a path (string) or a BGR image (numpy array).
    Returns:
        List of dictionaries with plate information or error string.
    """
    if isinstance(image_input, str):
        image = cv2.imread(image_input)
    else:
        # Prevent mutating the original frame reference in video streams
        image = image_input.copy() if image_input is not None else None
        
    if image is None:
        return "Error: Could not load image"
        
    # 1. Plate Detection (YOLO)
    detected_plates = detect_plate(image)
    
    if not detected_plates:
        return "Error: Plate not detected"
        
    results = []
    
    # 2. Process each detected plate
    for p in detected_plates:
        # OCR directly on the YOLO crop (EasyOCR handles its own internal binarization)
        text = predict_characters(p['crop'])
        
        # Format validation (Generic Alphanumeric 5-12 length)
        is_valid = bool(re.match(r'^[A-Z0-9]{5,12}$', text))
        
        results.append({
            'box': p['box'],
            'text': text,
            'confidence': p['confidence'],
            'is_valid_format': is_valid
        })
        
    return results
