import os
import xml.etree.ElementTree as ET
import cv2
import matplotlib.pyplot as plt

def parse_xml(xml_path):
    """
    Parses Pascal VOC XML for license plate annotations.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    filename = root.find('filename').text
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        objects.append({
            'name': name,
            'bbox': [xmin, ymin, xmax, ymax]
        })
        
    return filename, width, height, objects

def visualize_dataset_sample(data_dir, num_samples=5):
    """
    Visualizes a few samples from the dataset.
    """
    xml_files = [f for f in os.listdir(data_dir) if f.endswith('.xml')]
    samples = xml_files[:num_samples]
    
    for xml_file in samples:
        xml_path = os.path.join(data_dir, xml_file)
        filename, w, h, objects = parse_xml(xml_path)
        
        # Try both .jpg and .jpeg extensions if not exactly matching
        img_path = os.path.join(data_dir, filename)
        if not os.path.exists(img_path):
            img_path = img_path.replace('.jpg.jpeg', '.jpg')
        if not os.path.exists(img_path):
            img_path = img_path.replace('.jpg', '.jpg.jpeg')
            
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error reading image: {img_path}")
            continue
            
        for obj in objects:
            xmin, ymin, xmax, ymax = obj['bbox']
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(img, obj['name'], (xmin, ymin - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
        # Instead of plt.show(), just print info for now
        print(f"Processed {filename}: Found {len(objects)} plate(s). Text: {[obj['name'] for obj in objects]}")

if __name__ == "__main__":
    data_dir = "/Users/ankitkumar/Desktop/Image Processing  mini skill /archive-3/google_images"
    visualize_dataset_sample(data_dir)
