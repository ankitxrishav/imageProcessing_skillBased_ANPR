import cv2
import numpy as np

# We no longer need manual contour-based segmentation since YOLO and EasyOCR handle 
# bounding box extraction and text recognition sequentially.
# This file is kept only for historical reference or optional preprocessing.

def segment_characters(plate_img):
    """
    DEPRECATED in DL Pipeline: 
    EasyOCR does its own internal segmentation and recognition.
    """
    return [plate_img] 
