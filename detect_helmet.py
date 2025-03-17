import cv2
import torch
from ultralytics import YOLO
import winsound  # Windows-specific for alarm sound

# Load the trained model
model = YOLO("runs/detect/train/weights/yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)  # Change 0 to 1 if needed

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 on the frame
    results = model(frame)

    # Check if a helmet is detected
    helmet_detected = False
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])  # Get class ID
            if class_id == 0:  # 'with helmet' class ID
                helmet_detected = True

    # If no helmet detected, raise an alarm
    if not helmet_detected:
        winsound.Beep(1000, 500)  # Beep sound (frequency, duration)

    # Display results
    annotated_frame = results[0].plot()
    cv2.imshow("Helmet Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # Press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()
