# Real-Time Deep Learning ANPR System

An Automatic Number Plate Recognition system built with YOLOv8, EasyOCR, and Streamlit.
Designed for high-performance traffic camera feeds.

## Features
- **Deep Learning Pipeline**: YOLOv8 for bounding box plate detection, EasyOCR for confident Text Recognition.
- **Real-Time Video Feed Processing**: Draws neon bounding boxes on moving cars and extracts text via temporal tracker.
- **Static Dashboard Image Scan**: Detailed frame analysis for static pictures.
- **Rigorous Validation**: Uses complex Regular Expressions to heavily filter out OCR noise and display only confirmed valid plate numbers.

## Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```
3. Run Streamlit App:
   ```bash
   streamlit run src/app.py
   ```

## Train Custom Model
Open `notebooks/Train_Plate_Detector.ipynb` in VSCode to train the Ultralytics YOLOv8 model directly on your own Pascal VOC / YOLO dataset.
