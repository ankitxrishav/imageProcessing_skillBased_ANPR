import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# YOLOv8 License Plate Detector Training Pipeline\n",
    "This notebook will take your `archive-3` dataset, convert the Pascal VOC XML annotations to YOLO format, and train a YOLOv8 model for real-time license plate detection.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Required libraries for training\n",
    "import sys\n",
    "!{sys.executable} -m pip install ultralytics lxml opencv-python"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 1: Parse Pascal VOC XML and Convert to YOLO Format\n",
    "YOLO format expects `.txt` files in the same directory as images, with bounding boxes represented as `class x_center y_center width height` (normalized between 0 and 1)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import xml.etree.ElementTree as ET\n",
    "import shutil\n",
    "import random\n",
    "import glob\n",
    "\n",
    "# Paths to your data\n",
    "DATASET_DIR = '/Users/ankitkumar/Desktop/Image Processing  mini skill /archive-3/google_images'\n",
    "YOLO_DATA_DIR = '/Users/ankitkumar/Desktop/Image Processing  mini skill /anpr/data/yolo_dataset'\n",
    "\n",
    "os.makedirs(os.path.join(YOLO_DATA_DIR, 'images/train'), exist_ok=True)\n",
    "os.makedirs(os.path.join(YOLO_DATA_DIR, 'images/val'), exist_ok=True)\n",
    "os.makedirs(os.path.join(YOLO_DATA_DIR, 'labels/train'), exist_ok=True)\n",
    "os.makedirs(os.path.join(YOLO_DATA_DIR, 'labels/val'), exist_ok=True)\n",
    "\n",
    "def convert_voc_to_yolo(xml_path):\n",
    "    tree = ET.parse(xml_path)\n",
    "    root = tree.getroot()\n",
    "    \n",
    "    filename = root.find('filename').text\n",
    "    size = root.find('size')\n",
    "    w = int(size.find('width').text)\n",
    "    h = int(size.find('height').text)\n",
    "    \n",
    "    yolo_labels = []\n",
    "    for obj in root.findall('object'):\n",
    "        bndbox = obj.find('bndbox')\n",
    "        xmin = int(bndbox.find('xmin').text)\n",
    "        ymin = int(bndbox.find('ymin').text)\n",
    "        xmax = int(bndbox.find('xmax').text)\n",
    "        ymax = int(bndbox.find('ymax').text)\n",
    "        \n",
    "        # YOLO normalization\n",
    "        x_center = ((xmin + xmax) / 2) / w\n",
    "        y_center = ((ymin + ymax) / 2) / h\n",
    "        width = (xmax - xmin) / w\n",
    "        height = (ymax - ymin) / h\n",
    "        \n",
    "        # Class ID is 0 for Plate\n",
    "        yolo_labels.append(f\"0 {x_center} {y_center} {width} {height}\")\n",
    "        \n",
    "    return filename, yolo_labels\n",
    "\n",
    "xml_files = glob.glob(f\"{DATASET_DIR}/*.xml\")\n",
    "random.seed(42)\n",
    "random.shuffle(xml_files)\n",
    "split_idx = int(len(xml_files) * 0.85)\n",
    "train_xmls = xml_files[:split_idx]\n",
    "val_xmls = xml_files[split_idx:]\n",
    "\n",
    "def process_files(xml_list, split):\n",
    "    for xml_path in xml_list:\n",
    "        filename, labels = convert_voc_to_yolo(xml_path)\n",
    "        \n",
    "        # Handle filename mismatch in VOC\n",
    "        img_path = os.path.join(DATASET_DIR, filename)\n",
    "        if not os.path.exists(img_path):\n",
    "            img_path = img_path.replace('.jpg.jpeg', '.jpg')\n",
    "            if not os.path.exists(img_path):\n",
    "                img_path = img_path.replace('.jpg', '.jpg.jpeg')\n",
    "                if not os.path.exists(img_path):\n",
    "                    continue # Skip if image truly missing\n",
    "                    \n",
    "        base_name = os.path.splitext(os.path.basename(img_path))[0]\n",
    "        \n",
    "        # Copy image\n",
    "        shutil.copy(img_path, os.path.join(YOLO_DATA_DIR, f'images/{split}/{base_name}.jpg'))\n",
    "        \n",
    "        # Write label\n",
    "        with open(os.path.join(YOLO_DATA_DIR, f'labels/{split}/{base_name}.txt'), 'w') as f:\n",
    "            f.write('\\n'.join(labels))\n",
    "\n",
    "process_files(train_xmls, 'train')\n",
    "process_files(val_xmls, 'val')\n",
    "\n",
    "print(\"Finished converting Pascal VOC dataset to YOLO format.\")\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 2: Create YOLO Config Data File (`data.yaml`)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "yaml_content = f\"\"\"\\\n",
    "train: {YOLO_DATA_DIR}/images/train\n",
    "val: {YOLO_DATA_DIR}/images/val\n",
    "\n",
    "nc: 1\n",
    "names: ['plate']\n",
    "\"\"\"\n",
    "with open(os.path.join(YOLO_DATA_DIR, 'data.yaml'), 'w') as f:\n",
    "    f.write(yaml_content)\n",
    "print(\"data.yaml created.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 3: Train the YOLOv8 Model\n",
    "We use the pre-trained `yolov8n.pt` (Nano) model as a base and fine-tune it on your plates."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from ultralytics import YOLO\n",
    "import os\n",
    "\n",
    "# Load a pre-trained model\n",
    "model = YOLO('yolov8n.pt')\n",
    "\n",
    "# Train the model on your dataset for 15 epochs (increase epochs for better accuracy)\n",
    "YOLO_DATA_DIR = '/Users/ankitkumar/Desktop/Image Processing  mini skill /anpr/data/yolo_dataset'\n",
    "yaml_path = os.path.join(YOLO_DATA_DIR, 'data.yaml')\n",
    "results = model.train(data=yaml_path, epochs=15, imgsz=640, project='/Users/ankitkumar/Desktop/Image Processing  mini skill /anpr/models', name='yolo_plate_detector')\n",
    "\n",
    "print(\"Training Complete! Your weights are saved in anpr/models/yolo_plate_detector/weights/best.pt\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open("/Users/ankitkumar/Desktop/Image Processing  mini skill /anpr/notebooks/Train_Plate_Detector.ipynb", "w") as f:
    json.dump(notebook, f, indent=4)
