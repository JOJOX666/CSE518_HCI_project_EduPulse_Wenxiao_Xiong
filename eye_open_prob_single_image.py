# -*- coding: utf-8 -*-

from pathlib import Path
from typing import List, Dict, Any, Optional
import json, csv
import cv2
import math
import mediapipe as mp

# config params
INPUT_DIR = "./images2"
VIZ_DIR = "./viz_eye"
OUT_JSON = "eye_open_prob.json"
OUT_CSV = "eye_open_prob.csv"

# ear to probability mapping
A_THRESH = 0.12
B_THRESH = 0.24
MAPPING_MODE = "smoother"

# mediapipe face mesh indices
LEFT_EYE = dict(H=(33,133), V1=(159,145), V2=(158,153))
RIGHT_EYE = dict(H=(362,263), V1=(386,374), V2=(385,380))

# geometry tools
def _euclid(p, q) -> float:
    return float(math.hypot(p[0] - q[0], p[1] - q[1]))

def _smootherstep(t: float) -> float:
    # smooth s-curve
    return t**3 * (10 + t * (-15 + 6*t))

def _ear_to_prob_linear(ear: float, a: float, b: float) -> float:
    if ear <= a: return 0.0
    if ear >= b: return 1.0
    return float((ear - a) / (b - a))

def _ear_to_prob(ear: float, a: float, b: float, mode: str, s: float = 0.70) -> float:
    # map ear to probability
    if ear <= a:
        return 0.0
    if ear >= b:
        return 1.0

    t = (ear - a) / (b - a)
    t = max(0.0, min(1.0, t))
    t = t ** s # curve adjustment, less penalty for half-open

    if mode == "linear":
        return float(t)
    return float(_smootherstep(t))

# facemesh and ear calculation
mp_fm = mp.solutions.face_mesh

def _get_landmarks_xy(img_bgr, refine: bool=True):
    # return 468/478 landmarks in pixels
    h, w = img_bgr.shape[:2]
    with mp_fm.FaceMesh(
        static_image_mode=True,
        refine_landmarks=refine,
        max_num_faces=1,
        min_detection_confidence=0.5
    ) as fm:
        res = fm.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lms = res.multi_face_landmarks[0].landmark
    return [[float(pt.x * w), float(pt.y * h)] for pt in lms]

def _eye_six_points(pts, cfg) -> List[List[float]]:
    # return 6 points [p1, p2, p3, p4, p5, p6]
    p1, p4 = cfg["H"]
    a1, b1 = cfg["V1"]
    a2, b2 = cfg["V2"]
    return [pts[p1], pts[a1], pts[a2], pts[p4], pts[b2], pts[b1]]

def _ear_from_six(pts6: List[List[float]]) -> float:
    # formula: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    if len(pts6) != 6:
        return 0.0
    p1,p2,p3,p4,p5,p6 = pts6
    den = 2.0 * _euclid(p1, p4)
    if den <= 1e-6: return 0.0
    return float((_euclid(p2, p6) + _euclid(p3, p5)) / den)

# visualization
def _draw_eye_six_and_lines(canvas, pts6: List[List[float]], color):
    if len(pts6) != 6:
        return
    p1,p2,p3,p4,p5,p6 = pts6
    for (x,y) in pts6:
        cv2.circle(canvas, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)
    # draw reference lines
    def L(a,b):
        cv2.line(canvas, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 1, cv2.LINE_AA)
    L(p1,p4); L(p2,p6); L(p3,p5)

def _viz_one(img_bgr, L6, R6, earL, earR, earM, p_eye, out_path):
    out = img_bgr.copy()
    _draw_eye_six_and_lines(out, L6, (0,255,0)) # left eye green
    _draw_eye_six_and_lines(out, R6, (0,200,255)) # right eye yellow

    # top info bar
    txt1 = f"p_eye_open={p_eye:.2f}"
    txt2 = f"EAR_L={earL:.3f}  EAR_R={earR:.3f}  EAR_M={earM:.3f}"
    (tw, th), _ = cv2.getTextSize(txt1, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    bar = out.copy()
    cv2.rectangle(bar, (10, 10), (10+tw+30, 10+2*(th+12)+10), (0,0,0), -1)
    out = cv2.addWeighted(bar, 0.35, out, 0.65, 0)
    cv2.putText(out, txt1, (20, 10+th),            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,128,255), 2, cv2.LINE_AA)
    cv2.putText(out, txt2, (20, 10+2*(th+12)),     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,200,255), 2, cv2.LINE_AA)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)

# main process
def process_folder(
    image_dir: str = INPUT_DIR,
    viz_dir: str = VIZ_DIR,
    out_json: Optional[str] = OUT_JSON,
    out_csv: Optional[str]  = OUT_CSV,
    a_thresh: float = A_THRESH,
    b_thresh: float = B_THRESH,
    mapping_mode: str = MAPPING_MODE
) -> List[Dict[str, Any]]:
    exts = {".jpg",".jpeg",".png",".bmp",".webp"}
    paths = sorted([str(p) for p in Path(image_dir).glob("*") if p.suffix.lower() in exts])

    Path(viz_dir).mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    for p in paths:
        img = cv2.imread(p)
        if img is None:
            results.append({"image_path": p, "status": "read_fail",
                            "ear_left":"", "ear_right":"", "ear_mean":"", "p_eye_open":0.0,
                            "a_thresh":a_thresh, "b_thresh":b_thresh, "mapping_mode":mapping_mode})
            continue

        lms = _get_landmarks_xy(img, refine=True)
        if lms is None:
            results.append({"image_path": p, "status": "no_face_mesh",
                            "ear_left":"", "ear_right":"", "ear_mean":"", "p_eye_open":0.0,
                            "a_thresh":a_thresh, "b_thresh":b_thresh, "mapping_mode":mapping_mode})
            continue

        # calc ear
        
        L6 = _eye_six_points(lms, LEFT_EYE)
        R6 = _eye_six_points(lms, RIGHT_EYE)
        earL = _ear_from_six(L6)
        earR = _ear_from_six(R6)
        earM = 0.5 * (earL + earR)

        # calc prob
        p_eye = _ear_to_prob(earM, a_thresh, b_thresh, mapping_mode)

        # record
        rec = {
            "image_path": p, "status": "ok",
            "ear_left": earL, "ear_right": earR, "ear_mean": earM,
            "p_eye_open": p_eye,
            "a_thresh": a_thresh, "b_thresh": b_thresh, "mapping_mode": mapping_mode,
            "eye_landmarks_left":  L6,
            "eye_landmarks_right": R6
        }
        results.append(rec)

        # save viz
        out_path = Path(viz_dir) / (Path(p).stem + "_eye.jpg")
        _viz_one(img, L6, R6, earL, earR, earM, p_eye, out_path)

    # export json
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    # export csv
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "image_path","status","ear_left","ear_right","ear_mean",
                "p_eye_open","a_thresh","b_thresh","mapping_mode"
            ])
            w.writeheader()
            for r in results:
                # exclude landmarks for csv
                row = {k: r.get(k, "") for k in [
                    "image_path","status","ear_left","ear_right","ear_mean",
                    "p_eye_open","a_thresh","b_thresh","mapping_mode"
                ]}
                w.writerow(row)

    print(f"[Done] processed {len(results)} images; viz saved to: {viz_dir}/")
    return results


if __name__ == "__main__":
    if not Path(INPUT_DIR).exists():
        print(f"[WARN] Input folder not found: {INPUT_DIR}")
    process_folder()