from datetime import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import math
import cv2
import cvzone
import torch
import torchvision.models as models
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from image_to_text import predict_number_plate
from paddleocr import PaddleOCR

import os

app = Flask(__name__)

# Directories for file uploads and outputs
UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed_videos'
NUMBER_PLATE_DIR = "number_plate_images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(NUMBER_PLATE_DIR, exist_ok=True)

# Load the YOLO model
model = YOLO("best.pt")  # After training, update the location of best.pt

# PaddleOCR initialization (only once)
ocr = PaddleOCR(use_angle_cls=True, lang='en')

# Class names for YOLO model
classNames = ["with helmet", "without helmet", "rider", "number plate"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Use 'cuda' if available, else 'cpu'

# Load the pretrained ResNet50 model for helmet classification
resnet50 = models.resnet50(pretrained=True)
num_ftrs = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_ftrs, 2)  # Binary classification: with helmet, without helmet
resnet50 = resnet50.to(device)

# Preprocessing for ResNet50
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@app.route('/')
def index():
    return render_template('index.html')  # Render the HTML page for video uploads


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"error": "No video file selected"}), 400

    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    video_path = os.path.join(UPLOAD_FOLDER, video_file.filename)
    video_file.save(video_path)

    # Process the video (this can take time)
    output_path = process_video(video_path)

    return jsonify({"message": "Video processing completed!", "output": output_path}), 200

def classify_rider(img, x1, y1, x2, y2):
    # Crop the region containing the rider
    rider_img = img[y1:y2, x1:x2]
    rider_img_pil = Image.fromarray(cv2.cvtColor(rider_img, cv2.COLOR_BGR2RGB))  # Convert to PIL image

    # Preprocess the image for ResNet50
    rider_img_tensor = preprocess(rider_img_pil).unsqueeze(0).to(device)

    # Perform prediction with ResNet50
    resnet50.eval()
    with torch.no_grad():
        outputs = resnet50(rider_img_tensor)
        _, preds = torch.max(outputs, 1)
        return preds.item() == 0  # Returns True if with helmet, False otherwise

def process_video(video_path):
    # Open the video for processing
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return jsonify({"error": "Failed to open video"}), 400

    # Grab video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Initialize video writer for output
    output_file_name = f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    output_path = os.path.join(PROCESSED_FOLDER, output_file_name)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # Function to save the cropped number plate image
    def save_number_plate_image(img, file_name):
        file_path = os.path.join(NUMBER_PLATE_DIR, file_name)
        cv2.imwrite(file_path, img)

    # Process the video frame by frame
    while True:
        success, img = cap.read()  # Read each frame
        if not success:
            break  # Exit loop if no more frames

        # Convert frame to RGB (required for YOLO processing)
        new_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # YOLO detection
        results = model(new_img, stream=True, device=device)

        for r in results:
            boxes = r.boxes
            li = dict()
            rider_box = list()

            # Extract bounding boxes, confidence, and class predictions
            xy = boxes.xyxy
            confidences = boxes.conf
            classes = boxes.cls
            new_boxes = torch.cat((xy.to(device), confidences.unsqueeze(1).to(device), classes.unsqueeze(1).to(device)), 1)

            # Sort boxes and look for riders (class 2)
            new_boxes = new_boxes[new_boxes[:, -1].sort()[1]]
            indices = torch.where(new_boxes[:, -1] == 2)
            rows = new_boxes[indices]

            for box in rows:
                x1, y1, x2, y2 = map(int, box[:4])
                rider_box.append((x1, y1, x2, y2))

            for i, box in enumerate(new_boxes):
                x1, y1, x2, y2 = map(int, box[:4])
                w, h = x2 - x1, y2 - y1
                conf = round(float(box[4]) * 100) / 100
                cls = int(box[5])

                # Drawing bounding boxes and annotations
                if classNames[cls] == "with helmet" and conf >= 0.5:
                    cvzone.cornerRect(img, (x1, y1, w, h), l=15, rt=5, colorR=(0, 255, 0))
                    cvzone.putTextRect(img, f"{classNames[cls].upper()}", (x1 + 10, y1 - 10), scale=1.5,
                                       offset=10, thickness=2, colorT=(39, 40, 41), colorR=(0, 255, 0))

                elif classNames[cls] == "without helmet" and conf >= 0.5 or \
                        classNames[cls] == "rider" and conf >= 0.45 or \
                        classNames[cls] == "number plate" and conf >= 0.5:

                    if classNames[cls] == "rider":
                        rider_box.append((x1, y1, x2, y2))

                    if rider_box:
                        for j, rider in enumerate(rider_box):
                            if x1 + 10 >= rider_box[j][0] and y1 + 10 >= rider_box[j][1] and x2 <= rider_box[j][2] and \
                                    y2 <= rider_box[j][3]:
                                # highlight or outline objects detected by object detection models
                                cvzone.cornerRect(img, (x1, y1, w, h), l=15, rt=5, colorR=(255, 0, 0))
                                cvzone.putTextRect(img, f"{classNames[cls].upper()}", (x1 + 10, y1 - 10), scale=1.5,
                                                   offset=10, thickness=2, colorT=(39, 40, 41), colorR=(248, 222, 34))
                                li.setdefault(f"rider{j}", [])
                                li[f"rider{j}"].append(classNames[cls])
                                if classNames[cls] == "number plate":
                                    npx, npy, npw, nph, npconf = x1, y1, w, h, conf
                                    crop = img[npy:npy + h, npx:npx + w]

                                # Save number plate if rider is without helmet
                                if "without helmet" in li[f"rider{j}"] and "number plate" in li[f"rider{j}"]:
                                    npx, npy, npw, nph = x1, y1, w, h
                                    crop = img[npy:npy + h, npx:npx + w]

                                    # Save the number plate image
                                    file_name = f"number_plate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                                    save_number_plate_image(crop, file_name)
                                    print(f"Number plate image saved: {file_name}")

                            if li:
                                for key, value in li.items():
                                    if key == f"rider{j}":
                                        if len(list(set(li[f"rider{j}"]))) == 3:
                                            try:
                                                # crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) # for easy ocr
                                                vechicle_number, conf = predict_number_plate(crop, ocr)
                                                if vechicle_number and conf:
                                                    cvzone.putTextRect(img,
                                                                       f"{vechicle_number} {round(conf * 100, 2)}%",
                                                                       (x1, y1 - 50), scale=1.5, offset=10,
                                                                       thickness=2, colorT=(39, 40, 41),
                                                                       colorR=(105, 255, 255))
                                            except Exception as e:
                                                print(e)

        # Write processed frame to the output video
        output.write(img)
        cv2.imshow('Video', img)
        li = []
        rider_box = []

        # Exit loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release video resources
    cap.release()
    output.release()
    cv2.destroyAllWindows()

    return output_path





if __name__ == '__main__':
    app.run(debug=True)
