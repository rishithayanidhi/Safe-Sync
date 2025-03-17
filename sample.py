import os

label_folder = "D:/WORK/safe-sync detection/train/labels"

# Allowed file format for YOLO detection
allowed_ext = {".txt"}

for file in os.listdir(label_folder):
    file_path = os.path.join(label_folder, file)
    if not file.endswith(tuple(allowed_ext)):  # Delete non-txt files
        os.remove(file_path)
        print(f"Deleted: {file_path}")

print("✅ Segmentation files removed. Now dataset contains only bounding boxes.")
