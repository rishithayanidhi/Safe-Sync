from ultralytics import YOLO

if __name__ == '__main__':  # ✅ This is required for multiprocessing on Windows
    model = YOLO("yolov11n.pt")  # Load YOLO model
    model.train(data='data.yaml', epochs=50, imgsz=640, batch=8)
