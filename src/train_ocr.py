import tensorflow as tf
from tensorflow.keras import layers, models
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

def create_model(num_classes=36):
    """
    Creates a simple CNN for character recognition.
    Classes: 0-9, A-Z (36 total)
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def load_data(char_dir):
    """
    Loads characters from a directory structure: char_dir/class_name/images...
    """
    X = []
    y = []
    classes = sorted(os.listdir(char_dir))
    class_map = {cls: i for i, cls in enumerate(classes)}
    
    for cls in classes:
        cls_path = os.path.join(char_dir, cls)
        for img_name in os.listdir(cls_path):
            img = cv2.imread(os.path.join(cls_path, img_name), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (28, 28))
            X.append(img)
            y.append(class_map[cls])
            
    X = np.array(X).reshape(-1, 28, 28, 1) / 255.0
    y = np.array(y)
    return X, y, class_map

if __name__ == "__main__":
    print("This script is a template for training a custom OCR model.")
    print("To use it, prepare a directory with subfolders for each character (0-9, A-Z).")
    # Training logic would go here:
    # X, y, maps = load_data('path_to_data')
    # model = create_model()
    # model.fit(X, y, epochs=10)
    # model.save('anpr/models/cnn_ocr.h5')
