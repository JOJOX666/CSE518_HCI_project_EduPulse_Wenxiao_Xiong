# -*- coding: utf-8 -*-

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json, csv, math
import cv2


# basic tools
def _iou_xywh(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[0]+a[2], b[0]+b[2]); yB = min(a[1]+a[3], b[1]+b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    if inter <= 0: return 0.0
    areaA = max(0.0, a[2]) * max(0.0, a[3])
    areaB = max(0.0, b[2]) * max(0.0, b[3])
    return float(inter / (areaA + areaB - inter + 1e-6))

def _hand_scale(landmarks: List[List[float]], palm_idx: int = 0) -> float:
    if not landmarks or palm_idx >= len(landmarks): return 0.0
    px, py = landmarks[palm_idx]
    dists = []
    for i, (x, y) in enumerate(landmarks):
        if i == palm_idx: continue
        dists.append(math.hypot(x - px, y - py))
    if not dists: return 0.0
    dists.sort()
    mid = len(dists)//2
    return dists[mid] if len(dists)%2==1 else 0.5*(dists[mid-1]+dists[mid])

def _nearest_hand_point_distance(cx: float, cy: float, hands: List[Dict[str,Any]]) -> Tuple[float, Dict[str,Any], Tuple[float,float]]:
    min_d, best, best_pt = float('inf'), {}, (None, None)
    for h in hands:
        for (hx, hy) in h.get("landmarks", []):
            d = math.hypot(cx - hx, cy - hy)
            if d < min_d:
                min_d, best, best_pt = d, h, (hx, hy)
    return min_d, best, best_pt

import math

def _smoothstep(t: float) -> float:
    # cubic smooth interpolation (c1): 0->1
    return t * t * (3.0 - 2.0 * t)

def _smootherstep(t: float) -> float:
    # quintic smooth interpolation (c2): 0->1
    return t**3 * (10 + t * (-15 + 6*t))

def _f_distance_to_prob(d_norm: float) -> float:
    # key distances (more tolerant)
    a, b, c = 0.15, 0.35, 0.60
    # target probabilities
    p_a, p_b, p_c = 1.00, 0.90, 0.35

    x = max(0.0, float(d_norm))

    if x <= a:
        # close enough: full score
        return 1.0

    elif x <= b:
        # [a,b] smoothstep p_a to p_b (slow drop)
        t = (x - a) / (b - a)
        s = _smoothstep(t)
        p = p_a + (p_b - p_a) * s
        return float(p)

    elif x <= c:
        # [b,c] smootherstep p_b to p_c (slow then fast)
        t = (x - b) / (c - b)
        s = _smootherstep(t)
        p = p_b + (p_c - p_b) * s
        return float(p)

    else:
        # far tail: gentle logistic drop to 0
        # low at 0.90, near 0 at 1.20
        k, x0 = 16.0, 0.90
        tail = 1.0 / (1.0 + math.exp(k * (x - x0))) # x > x0 -> quick drop to 0
        # connect with p_c
        return float(p_c * tail)


# compute single frame
def _compute_one(entry: Dict[str,Any],
                 phone_conf_thresh: float,
                 low_conf_downweight: float,
                 overlap_gamma: float) -> Dict[str,Any]:
    W, H = int(entry["width"]), int(entry["height"])
    phones = [b for b in entry.get("phone_boxes", []) if b[4] >= phone_conf_thresh]
    if not phones:
        return {"image_path": entry.get("image_path",""),
                "has_phone": False, "p_phone_use": 0.0, "debug": None}

    phones.sort(key=lambda x: x[4], reverse=True)
    b = phones[0]
    cx = b[0] + b[2]/2.0
    cy = b[1] + b[3]/2.0

    hands = entry.get("hands", [])
    if hands:
        min_d, best_hand, best_pt = _nearest_hand_point_distance(cx, cy, hands)
    else:
        min_d, best_hand, best_pt = float('inf'), {}, (None, None)

    # robust scale selection S (hand/phone/img)
    S_img = math.hypot(W, H) # fallback
    S_hand = None
    S_phone = None

    # hand scale (median dist)
    if best_hand and best_hand.get("landmarks"):
        S_est = _hand_scale(best_hand["landmarks"])
        if S_est and S_est > 1e-3:
            S_hand = float(S_est)

    # phone scale (bbox diag)
    bx, by, bw, bh = b[:4]
    if bw > 1.0 and bh > 1.0:
        S_phone = float(math.hypot(bw, bh))

    # select/fuse
    if S_hand is not None and S_phone is not None:
        # fusion (hand dominant, phone compensates perspective)
        S = 0.6 * S_hand + 0.4 * S_phone
        scale_src = "S12_hand+phone"
    elif S_phone is not None:
        S = S_phone
        scale_src = "S4_phone"
    elif S_hand is not None:
        S = S_hand
        scale_src = "S2_hand"
    else:
        S = S_img
        scale_src = "S3_imgdiag"

    # clamp range
    S_min = 0.08 * S_img # 8% of img diag
    S_max = 0.60 * S_img # 60% of img diag
    S = float(max(S_min, min(S_max, S)))

    # calc d_norm
    d_norm = min_d / (S + 1e-6)

    d_norm = min_d / (S + 1e-6)
    p_use = _f_distance_to_prob(d_norm)

    # overlap boost
    overlap = 0.0
    if best_hand and "bbox" in best_hand:
        overlap = _iou_xywh(b[:4], best_hand["bbox"])
        if overlap > 0.05:
            p_use = max(p_use, overlap_gamma)

    # downweight low conf phone
    phone_conf = float(b[4])
    if phone_conf < 0.5:
        p_use *= low_conf_downweight

    # no hand visible -> conservative low val
    if not hands or min_d == float('inf'):
        p_use = min(p_use, 0.2)

    p_use = float(max(0.0, min(1.0, p_use)))
    return {
        "image_path": entry.get("image_path",""),
        "has_phone": True,
        "p_phone_use": p_use,
        "debug": {
            "phone_conf": phone_conf,
            "d_norm": float(d_norm),
            "scale_value": float(S),
            "scale_src": scale_src,
            "overlap": float(overlap),
            "used_box": [float(x) for x in b[:4]],
            "phone_center": (float(cx), float(cy)),
            "nearest_hand_point": (None if best_pt[0] is None else float(best_pt[0]),
                                   None if best_pt[1] is None else float(best_pt[1])),
            "nearest_hand_bbox": (best_hand.get("bbox") if best_hand else None)
        }
    }


# viz tools
def _put_multi_line_text(img, lines, org=(10, 24), line_h=22, color=(0,128,255), scale=0.6, thick=2):
    x, y = org
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x, y + i*line_h), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def _draw_debug_overlay(img_bgr, entry, result, out_path):
    if img_bgr is None: return
    # draw phone boxes
    for x,y,w,h,conf in entry.get("phone_boxes", []):
        cv2.rectangle(img_bgr, (int(x),int(y)), (int(x+w),int(y+h)), (0,255,0), 2)
        cv2.putText(img_bgr, f"phone {conf:.2f}", (int(x), max(0,int(y)-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 1, cv2.LINE_AA)

    # draw hand bbox + landmarks
    for hnd in entry.get("hands", []):
        if "bbox" in hnd:
            bx,by,bw,bh = hnd["bbox"]
            cv2.rectangle(img_bgr, (int(bx),int(by)), (int(bx+bw),int(by+bh)), (255,0,0), 2)
        for (hx,hy) in hnd.get("landmarks", []):
            cv2.circle(img_bgr, (int(hx),int(hy)), 2, (255,0,0), -1)

    # draw line from phone center to nearest hand point
    dbg = result.get("debug") or {}
    cxcy = dbg.get("phone_center")
    hp = dbg.get("nearest_hand_point")
    if cxcy and None not in cxcy:
        cv2.circle(img_bgr, (int(cxcy[0]), int(cxcy[1])), 4, (0,255,0), -1)
    if hp and None not in hp:
        cv2.circle(img_bgr, (int(hp[0]), int(hp[1])), 4, (255,0,0), -1)
    if cxcy and hp and None not in cxcy and None not in hp:
        cv2.line(img_bgr, (int(cxcy[0]), int(cxcy[1])), (int(hp[0]), int(hp[1])), (0,255,255), 2)

    # top-left text info
    lines = [
        f"p_phone_use = {result['p_phone_use']:.2f}",
        f"d_norm      = {dbg.get('d_norm', 0):.3f}",
        f"S({dbg.get('scale_src','')}) = {dbg.get('scale_value',0):.2f}px",
        f"IoU(hand,phone) = {dbg.get('overlap',0):.3f}"
    ]
    _put_multi_line_text(img_bgr, lines, org=(10, 26), line_h=24, color=(0,128,255), scale=0.7, thick=2)

    cv2.imwrite(out_path, img_bgr)


# batch interface
def compute_phone_use(
    detections_or_json: List[Dict[str,Any]] | str,
    phone_conf: float = 0.30,
    low_conf_downweight: float = 0.7,
    overlap_gamma: float = 0.7,
    save_json_path: Optional[str] = None,
    save_csv_path: Optional[str] = None,
    viz_dir: Optional[str] = None
) -> List[Dict[str,Any]]:

    data = json.load(open(detections_or_json, "r", encoding="utf-8")) if isinstance(detections_or_json, str) else detections_or_json
    results = []

    if viz_dir:
        Path(viz_dir).mkdir(parents=True, exist_ok=True)

    for entry in data:
        r = _compute_one(entry, phone_conf, low_conf_downweight, overlap_gamma)
        results.append(r)

        # visualize
        if viz_dir and r["image_path"]:
            img = cv2.imread(r["image_path"])
            if img is not None:
                outp = Path(viz_dir) / (Path(r["image_path"]).stem + "_viz.jpg")
                _draw_debug_overlay(img, entry, r, str(outp))

    if save_json_path:
        Path(save_json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    if save_csv_path:
        with open(save_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_path","has_phone","p_phone_use",
                        "phone_conf","d_norm","scale_value","scale_src","overlap"])
            for r in results:
                dbg = r.get("debug", {}) or {}
                w.writerow([
                    r.get("image_path",""),
                    int(r["has_phone"]),
                    f"{r['p_phone_use']:.4f}",
                    f"{dbg.get('phone_conf','')}",
                    f"{dbg.get('d_norm','')}",
                    f"{dbg.get('scale_value','')}",
                    f"{dbg.get('scale_src','')}",
                    f"{dbg.get('overlap','')}",
                ])

    return results


# run test directly
if __name__ == "__main__":
    out = compute_phone_use(
        detections_or_json="detections.json",
        phone_conf=0.30,
        low_conf_downweight=0.7,
        overlap_gamma=0.7,
        save_json_path="phone_use.json",
        save_csv_path="phone_use.csv",
        viz_dir="./viz_out"
    )
    print(f"Viz done: {len(out)} images, saved to ./viz_out/")