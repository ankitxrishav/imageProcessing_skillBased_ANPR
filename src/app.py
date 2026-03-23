import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from main import run_anpr
from detection import detect_plate
from ocr import predict_characters

# Page Configuration
st.set_page_config(page_title="Deep Learning ANPR (Real-Time)", layout="wide", page_icon="🚦")

st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #ffffff; }
    h1 { text-align: center; color: #00FF41; font-size: 3em !important; font-family: monospace; }
    .stButton>button { width: 100%; border-radius: 5px; background-color: #00FF41; color: black; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

st.title("🚦 Traffic Camera ANPR")
st.markdown("### Real-Time Deep Learning System (YOLOv8 + EasyOCR)")

st.sidebar.title("Controls")
app_mode = st.sidebar.radio("View Mode", ["Dashboard Image Scan", "Real-Time Video Feed"])

if app_mode == "Dashboard Image Scan":
    st.header("Static Camera Scan")
    uploaded_file = st.file_uploader("Upload a traffic image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        ext = os.path.splitext(uploaded_file.name)[1]
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        tfile.write(uploaded_file.read())
        tfile.flush() # ensure data is written before cv2 reads it
        
        image = cv2.imread(tfile.name)
        if image is None:
            st.error("Error: Could not read the uploaded image format.")
        else:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Incoming Feed", use_container_width=True)
            
            with st.spinner("Running deep learning models (YOLO -> EasyOCR)..."):
                results = run_anpr(image)
                
                if isinstance(results, str):
                    st.error(results)
                else:
                    for p in results:
                        x1, y1, x2, y2 = p['box']
                        text = p['text']
                        
                        # Highlight plate
                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        if text:
                            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
                            cv2.rectangle(image, (x1, y1 - th - 15), (x1 + tw, y1), (0, 255, 0), -1)
                            cv2.putText(image, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
                            
                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.image(cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), caption=f"Confidence: {p['confidence']:.2f}")
                        with col2:
                            st.subheader(f"🚗 Plate: {text}")
                            if p['is_valid_format']:
                                st.success("Format: VERIFIED STATE FORMAT")
                            else:
                                st.warning("Format: UNKNOWN / VERIFYING...")
                    
                    # Show full annotated
                    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Final Output", use_container_width=True)
            
            os.unlink(tfile.name)

elif app_mode == "Real-Time Video Feed":
    st.header("Live Feed Processing")
    
    # Dataset Folder for Videos
    video_dir = "/Users/ankitkumar/Desktop/Image Processing  mini skill /archive-4"
    video_files = [f for f in os.listdir(video_dir) if f.endswith((".mp4", ".avi"))] if os.path.exists(video_dir) else []
    
    selected_video = st.sidebar.selectbox("Select Traffic Feed", ["None"] + video_files)
    upload_video = st.sidebar.file_uploader("Or Upload Custom Feed", type=["mp4"])
    
    video_path = None
    if upload_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(upload_video.read())
        video_path = tfile.name
    elif selected_video != "None":
        video_path = os.path.join(video_dir, selected_video)

    if video_path:
        st.video(video_path)
        
        if st.button("🔴 Start Real-Time Deep Learning Analysis"):
            frame_window = st.empty()
            cap = cv2.VideoCapture(video_path)
            
            import collections
            import re
            
            skip_frames = 1
            frame_count = 0
            
            # { "text": {"box": (x1,y1,x2,y2), "ttl": 15} }
            tracked_plates = {}
            # Count frequency of valid plates
            unique_plates = collections.Counter()
            
            # Universal plate filter: 5 to 12 alphanumeric characters, no spaces/special chars
            PLATE_REGEX = re.compile(r'^[A-Z0-9]{5,12}$')
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Decrement TTL and remove expired trackers
                for text in list(tracked_plates.keys()):
                    tracked_plates[text]['ttl'] -= 1
                    if tracked_plates[text]['ttl'] <= 0:
                        del tracked_plates[text]
                    
                if frame_count % skip_frames == 0:
                    detected_boxes = detect_plate(frame)
                    
                    for p in detected_boxes:
                        # OCR text
                        text = predict_characters(p['crop'])
                        if not text:
                            continue
                            
                        # Record valid plates
                        if PLATE_REGEX.match(text):
                            unique_plates[text] += 1
                        elif len(text) > 4:
                            # For visualization, we keep slightly invalid text to show we see *something*
                            pass
                            
                        # Update tracker with fresh box and reset TTL (keeps it on screen for 1 second at 30fps)
                        tracked_plates[text] = {'box': p['box'], 'ttl': 30}
                        
                # Draw tracked boxes
                for text, data in tracked_plates.items():
                    x1, y1, x2, y2 = data['box']
                    if text:
                        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
                        cv2.rectangle(frame, (x1, y1 - th - 15), (x1 + tw, y1), (0, 255, 0), -1)
                        cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
                
                # Convert BGR to RGB for Streamlit
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_window.image(frame)
                
                frame_count += 1
                
            cap.release()
            st.success("Feed End.")
            
            st.markdown("---")
            st.markdown("## 📋 Verified License Plates")
            st.caption("Filtered to show valid alphanumeric formats (5-12 chars) to eliminate UI & OCR noise.")
            
            if not unique_plates:
                st.info("No appropriately formatted plates were recognized in this video.")
            else:
                # Sort by frequency
                for pl, count in unique_plates.most_common():
                    st.markdown(f"- **{pl}** *(Detected in {count} frames)*")
