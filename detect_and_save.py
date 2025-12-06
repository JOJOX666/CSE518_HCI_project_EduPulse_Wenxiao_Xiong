# -*- coding: utf-8 -*-

from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
except Exception:
    mp_hands = None


def _detect_phones_yolo(model, img_bgr, conf_thres=0.3, device="cuda:0", half=True):
    #return [[x, y, w, h, conf], ...] in pixels, only 'cell phone
    h, w = img_bgr.shape[:2]
    results = model.predict(
        source=img_bgr,
        conf=conf_thres,
        device=device,
        half=half,
        verbose=False
    )
    boxes_out = []
    if not results:
        return boxes_out
    names = results[0].names
    for b in results[0].boxes:
        cls_id = int(b.cls.item())
        name = names.get(cls_id, str(cls_id)).lower()
        if name not in ["cell phone", "cellphone", "phone"]:
            continue
        x1, y1, x2, y2 = [float(v) for v in b.xyxy.squeeze().tolist()]
        conf = float(b.conf.item())
        x = max(0.0, min(x1, w - 1))
        y = max(0.0, min(y1, h - 1))
        ww = max(0.0, min(x2 - x1, w - x))
        hh = max(0.0, min(y2 - y1, h - y))
        if ww > 1 and hh > 1:
            boxes_out.append([x, y, ww, hh, conf])
    return boxes_out


def _detect_hands_mediapipe(img_bgr, max_num_hands=2,
                            min_det_conf=0.3, min_track_conf=0.3):
    # return hands: [{score, bbox, landmarks}] in pixels
    if mp_hands is None:
        return []
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=max_num_hands,
        min_detection_confidence=min_det_conf,
        min_tracking_confidence=min_track_conf
    ) as hands:
        res = hands.process(img_rgb)

    out = []
    if not res.multi_hand_landmarks:
        return out

    for landmarks, handedness in zip(res.multi_hand_landmarks, res.multi_handedness):
        pts = []
        xs, ys = [], []
        for lm in landmarks.landmark:
            x_px, y_px = float(lm.x * w), float(lm.y * h)
            pts.append([x_px, y_px])
            xs.append(x_px); ys.append(y_px)
        x_min, x_max = float(min(xs)), float(max(xs))
        y_min, y_max = float(min(ys)), float(max(ys))
        bbox = [x_min, y_min, max(1.0, x_max - x_min), max(1.0, y_max - y_min)]
        score = (float(handedness.classification[0].score)
                 if handedness and handedness.classification else 1.0)
        out.append({"score": score, "bbox": bbox, "landmarks": pts})
    return out


def detect_images(
    image_paths: List[str],
    yolo_weights: str = "yolov8n.pt",
    phone_conf: float = 0.30,
    max_hands: int = 2,
    save_json_path: Optional[str] = None,
    yolo_device: str | int = "cuda:0", # default use first gpu
    yolo_half: bool = True # default fp16
) -> List[Dict[str, Any]]:

    # expand files/folders
    expanded: List[str] = []
    for p in image_paths:
        pth = Path(p)
        if pth.is_dir():
            for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.webp"):
                expanded.extend(sorted(str(x) for x in pth.glob(ext)))
        elif pth.is_file():
            expanded.append(str(pth))
    if not expanded:
        raise FileNotFoundError("No images found (check paths or extensions).")

    if YOLO is None:
        raise RuntimeError("Ultralytics not installed, please pip install ultralytics")

    model = YOLO(yolo_weights) # specify device

    all_results: List[Dict[str, Any]] = []
    for p in expanded:
        img = cv2.imread(p)
        if img is None:
            print(f"[WARN] Failed to read: {p}")
            continue
        h, w = img.shape[:2]

        phones = _detect_phones_yolo(
            model, img, conf_thres=phone_conf, device=yolo_device, half=yolo_half
        )
        hands = _detect_hands_mediapipe(img, max_num_hands=max_hands)

        all_results.append({
            "image_path": p,
            "width": int(w),
            "height": int(h),
            "phone_boxes": phones,
            "hands": hands
        })

    if save_json_path:
        Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    return all_results


# usage example
if __name__ == "__main__":
    data = detect_images(
        image_paths=["./images"], # folder or list of image paths
        yolo_weights="yolov8n.pt",
        phone_conf=0.30,
        max_hands=2,
        save_json_path="detections.json"
    )
    print(f"Done. Processed {len(data)} images. Saved to detections.json")