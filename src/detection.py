import cv2
import os
import urllib.request
from ultralytics import YOLO

# We check if the user has trained the model yet
MODEL_PATH = "anpr/models/yolo_plate_detector/weights/best.pt"
if not os.path.exists(MODEL_PATH):
    # Fallback to a pre-trained small YOLO model so the code doesn't crash
    # It will detect "cars" instead of perfectly cropping plates until they run the notebook
    print(f"Warning: Custom trained model not found at {MODEL_PATH}.")
    print("Using default `yolov8n.pt`. It will detect vehicles instead of tight plates until you run the training notebook.")
    MODEL_PATH = "yolov8n.pt"

model = YOLO(MODEL_PATH)

def detect_plate(image):
    """
    Detects plates (or vehicles) using YOLOv8.
    
    Returns:
        List of dictionaries containing bounding box, confidence, and cropped image.
    """
    # YOLO inference. Lower confidence threshold slightly to find difficult plates.
    results = model(image, verbose=False, conf=0.15)
    plates = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            # If using the fallback yolov8n, filter to cars/trucks/buses (classes 2, 5, 7)
            if MODEL_PATH == "yolov8n.pt" and cls_id not in [2, 5, 7]:
                continue
            elif MODEL_PATH != "yolov8n.pt" and conf < 0.5:
                continue # Filter low confidence custom plate detections
                
            plate_crop = image[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue
                
            plates.append({
                'box': (x1, y1, x2, y2),
                'confidence': conf,
                'class': cls_id,
                'crop': plate_crop
            })
            
    return plates
