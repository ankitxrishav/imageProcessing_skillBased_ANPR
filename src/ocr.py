import easyocr
import cv2
import ssl

# Fix for SSL certificate errors on some Macs when downloading EasyOCR models
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Initialize EasyOCR reader once (loads into memory)
reader = easyocr.Reader(['en'], gpu=False)

def predict_characters(plate_img):
    """
    Recognizes text from a cropped plate image using EasyOCR.
    EasyOCR uses Deep Learning (CRNN with ResNet backend) and is much 
    better for natural scene text than basic Tesseract.
    """
    if plate_img is None or plate_img.size == 0:
        return ""
        
    # Read text from image
    results = reader.readtext(plate_img)
    
    text = ""
    for (bbox, t, prob) in results:
        # Ignore very low confidence OCR
        if prob > 0.2:
            # Clean text (only alphanum)
            clean_t = ''.join(e for e in t if e.isalnum()).upper()
            text += clean_t
            
    return text
