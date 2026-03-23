import cv2
import time
from detection import detect_plate
from ocr import predict_characters
import sys

def process_video(video_path, output_path=None, display=False, skip_frames=2):
    """
    Processes a video file using YOLOv8 for detection and EasyOCR for text.
    Draws bounding boxes directly on moving vehicles for a real-time traffic camera feel.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
        
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
    frame_count = 0
    start_time = time.time()
    
    # Keep track of plates to draw them continuously even on skipped frames
    last_plates = []
    
    print("Processing video stream...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run detection and OCR every N frames for speed
        if frame_count % skip_frames == 0:
            detected_boxes = detect_plate(frame)
            last_plates = []
            
            for p in detected_boxes:
                # Run EasyOCR on the cropped plate/car region
                text = predict_characters(p['crop'])
                last_plates.append({
                    'box': p['box'],
                    'text': text
                })
                
        # Overlay the tracked detections
        for p in last_plates:
            x1, y1, x2, y2 = p['box']
            text = p['text']
            
            # Draw neon green box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Print recognized text
            if text:
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), (0, 255, 0), -1)
                cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
        if writer:
            writer.write(frame)
            
        if display:
            cv2.imshow("Traffic Camera - ANPR", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        frame_count += 1
        
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    end_time = time.time()
    print(f"Video processing complete. Processed {frame_count} frames in {end_time - start_time:.2f}s.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python video_processing.py <video_path> [output_path]")
        sys.exit(1)
        
    v_path = sys.argv[1]
    o_path = sys.argv[2] if len(sys.argv) > 2 else "anpr/data/output_video.mp4"
    
    process_video(v_path, o_path, display=True)
