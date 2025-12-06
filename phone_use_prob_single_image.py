from detect_and_save import detect_images
from compute_phone_use import compute_phone_use

# 1. detect
detections = detect_images(
    image_paths=["./images2"],
    yolo_weights="yolov8n.pt",
    phone_conf=0.20,
    max_hands=2,
    save_json_path="detections.json",
    yolo_device="cuda:0", # use gpu
    yolo_half=True # fp16
)

# 2. compute and visualize
results = compute_phone_use(
    detections_or_json=detections,
    viz_dir="./viz_out",
    save_json_path="phone_use.json",
    save_csv_path="phone_use.csv"
)

print(results[0])