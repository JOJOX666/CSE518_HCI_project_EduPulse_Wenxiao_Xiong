from pathlib import Path
import json, csv, math, os
import cv2
import numpy as np

# config
INPUT_DIR = "./images" # input folder
OUT_DIR = "./viz_images" # output folder
OUT_JSON = "summary.json"
OUT_CSV = "summary.csv"

# import modules
from detect_and_save import detect_images
from compute_phone_use import compute_phone_use

import mediapipe as mp
mp_fd = mp.solutions.face_detection
mp_fm = mp.solutions.face_mesh

try:
    from head_pose_single_image import detect_face_bbox as hp_detect_face_bbox
    from head_pose_single_image import get_nose_tip_from_roi as hp_get_nose_tip
except Exception:
    hp_detect_face_bbox = None
    hp_get_nose_tip = None

from sixdrepnet import SixDRepNet

# try to get ear config if available
try:
    import eye_open_prob_single_image as eye_mod
except Exception:
    eye_mod = None

# color ranges
RED_RANGE = ((0, 0, 160), (60, 60, 255))
GREEN_RANGE = ((0, 160, 0), (60, 255, 60))
BLUE_RANGE = ((160, 0, 0), (255, 60, 60))

# helpers
def _mask_color(img, low, high):
    return cv2.inRange(img, np.array(low, np.uint8), np.array(high, np.uint8))

def _fmt_angle(val):
    return "NA" if (val is None or (isinstance(val, float) and np.isnan(val))) else f"{val:+.1f}"

def _furthest_from(origin, pts):
    if pts.size == 0:
        return None
    ox, oy = origin
    d2 = (pts[:,0]-ox)**2 + (pts[:,1]-oy)**2
    j = int(np.argmax(d2))
    return (int(pts[j,0]), int(pts[j,1]))

def _axis_endpoint(axis_overlay, origin, color_range):
    mask = _mask_color(axis_overlay, color_range[0], color_range[1])
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], 1)
    ox, oy = origin
    keep = ((pts[:,0]-ox)**2 + (pts[:,1]-oy)**2) > 9
    pts = pts[keep]
    return _furthest_from(origin, pts) if pts.size else None

def _put_panel(img, lines, org=(12, 28), line_h=24, color=(0,128,255)):
    x, y = org
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] for t in lines) + 24
    h = line_h * len(lines) + 20
    bg = img.copy()
    cv2.rectangle(bg, (x-10, y-22), (x-10+w, y-22+h), (0,0,0), -1)
    img[:] = cv2.addWeighted(bg, 0.35, img, 0.65, 0)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x, y + i*line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def _face_bbox(img_bgr):
    if hp_detect_face_bbox is not None:
        return hp_detect_face_bbox(img_bgr)
    h, w = img_bgr.shape[:2]
    with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        res = fd.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return None
    det = max(res.detections, key=lambda d: d.score[0] if d.score else 0.0)
    bb = det.location_data.relative_bounding_box
    x1 = int(max(0, bb.xmin*w)); y1 = int(max(0, bb.ymin*h))
    x2 = int(min(w-1, (bb.xmin + bb.width)*w))
    y2 = int(min(h-1, (bb.ymin + bb.height)*h))
    if x2<=x1 or y2<=y1: return None
    bw, bh = x2-x1, y2-y1
    mx = int(0.10*bw); my = int(0.10*bh)
    return [max(0, x1-mx), max(0, y1-my), min(w-1, x2+mx), min(h-1, y2+my)]

def _nose_tip(img_bgr, bbox):
    if hp_get_nose_tip is not None:
        return hp_get_nose_tip(img_bgr, bbox)
    x1,y1,x2,y2 = bbox
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0: return None
    with mp_fm.FaceMesh(static_image_mode=True, refine_landmarks=True,
                        max_num_faces=1, min_detection_confidence=0.5) as fm:
        res = fm.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks: return None
    lms = res.multi_face_landmarks[0].landmark
    nose = lms[1]
    nx = int(x1 + nose.x*(x2-x1)); ny = int(y1 + nose.y*(y2-y1))
    h, w = img_bgr.shape[:2]
    if 0 <= nx < w and 0 <= ny < h:
        return (nx, ny)
    return None

# ear helpers
LEFT_EYE = dict(H=(33,133), V1=(159,145), V2=(158,153))
RIGHT_EYE = dict(H=(362,263), V1=(386,374), V2=(385,380))

def _euclid(p,q): return float(math.hypot(p[0]-q[0], p[1]-q[1]))
def _eye6(pts, cfg):
    p1,p4 = cfg["H"]; a1,b1 = cfg["V1"]; a2,b2 = cfg["V2"]
    return [pts[p1], pts[a1], pts[a2], pts[p4], pts[b2], pts[b1]]

def _ear_from6(ps):
    p1,p2,p3,p4,p5,p6 = ps
    den = 2.0*_euclid(p1,p4)
    if den <= 1e-6: return 0.0
    return float((_euclid(p2,p6) + _euclid(p3,p5)) / den)

A_THRESH = getattr(eye_mod, "A_THRESH", 0.12) if eye_mod else 0.18
B_THRESH = getattr(eye_mod, "B_THRESH", 0.24) if eye_mod else 0.28
def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u**3*(10 - 15*u + 6*u*u)

def _ear_to_prob(ear, a, b):
    if ear <= a: return 0.0
    if ear >= b: return 1.0
    return float(_smootherstep((ear - a)/(b - a)))

# head pose anisotropy + sigmoid
def _head_pose_score(yaw_deg: float, pitch_deg: float, alpha=22.0, beta=9.0, gamma=8.0) -> float:
    if yaw_deg is None or pitch_deg is None:
        return 0.0
    a = math.sqrt((abs(yaw_deg)/alpha)**2 + (abs(pitch_deg)/beta)**2)
    return 1.0 / (1.0 + math.exp(-gamma*(1.0 - a)))

# dynamic gate
def _gate(x: float, t1: float, t2: float) -> float:
    if x <= t1: return 0.0
    if x >= t2: return 1.0
    return _smootherstep((x - t1)/(t2 - t1))

def _draw_pulse_bar(img, A, right_margin=20, width=24, top_margin=20, bottom_margin=40):
    # vertical attention bar on the right
    # color: green -> yellow -> red
    H, W = img.shape[:2]
    A = float(max(0.0, min(1.0, A)))

    # bar area
    bar_h = H - top_margin - bottom_margin
    x0 = W - right_margin - width
    x1 = W - right_margin
    y0 = top_margin
    y1 = top_margin + bar_h

    # bg transparency
    bg = img.copy()
    cv2.rectangle(bg, (x0-6, y0-6), (x1+6, y1+6), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(bg, 0.35, img, 0.65, 0)

    # full gradient
    full_grad = np.zeros((bar_h, width, 3), dtype=np.uint8)
    for r in range(bar_h):
        t = r / max(1, bar_h - 1)
        if t < 0.5:
            # green -> yellow
            u = t / 0.5
            color = (0, 255, int(255 * u))
        else:
            # yellow -> red
            u = (t - 0.5) / 0.5
            color = (0, int(255 * (1 - u)), 255)
        full_grad[r, :, :] = color

    # fill based on A
    fill_h = int(bar_h * A)
    if fill_h > 0:
        grad_slice = full_grad[bar_h - fill_h: bar_h, :, :]
        img[y1 - fill_h:y1, x0:x1] = grad_slice

    # border
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 2, cv2.LINE_AA)

    # text
    txt = f"A={A:.2f}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cy = int((y0 + y1) / 2 + th / 2)
    cv2.putText(img, txt, (x0 - tw - 10, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

def process_one_image(path, yolo_device="cuda:0", yolo_half=True, phone_conf=0.20):
    img = cv2.imread(path)
    if img is None:
        return None, None

    Himg, Wimg = img.shape[:2]
    canvas = img.copy()

    # 1. head pose
    yaw=pitch=roll=None
    bbox = _face_bbox(img)
    if bbox:
        x1,y1,x2,y2 = bbox
        nose = _nose_tip(img, bbox) or ((x1+x2)//2, (y1+y2)//2)
        cx, cy = nose
        model = SixDRepNet()
        face = img[y1:y2, x1:x2]
        pitch_, yaw_, roll_ = model.predict(face)
        pitch = float(np.squeeze(pitch_)); yaw = float(np.squeeze(yaw_)); roll = float(np.squeeze(roll_))

        axis_overlay = np.zeros_like(img)
        axis_len_face = int(0.55*(x2-x1))
        model.draw_axis(axis_overlay, yaw, pitch, roll, tdx=cx, tdy=cy, size=axis_len_face)
        end_r = _axis_endpoint(axis_overlay, (cx, cy), RED_RANGE)
        end_g = _axis_endpoint(axis_overlay, (cx, cy), GREEN_RANGE)
        end_b = _axis_endpoint(axis_overlay, (cx, cy), BLUE_RANGE)

        if end_r and end_g and end_b:
            vx = np.array([end_r[0]-cx, end_r[1]-cy], np.float32)
            vy = np.array([end_g[0]-cx, end_g[1]-cy], np.float32)
            len_x = float(np.linalg.norm(vx)); len_y = float(np.linalg.norm(vy))
            Ax = (vx/(len_x+1e-12))*(len_x*0.7)
            Ay = (vy/(len_y+1e-12))*(len_y*0.7)
            c = np.array([cx, cy], np.float32)
            p0 = (c - Ax - Ay).astype(int); p1 = (c + Ax - Ay).astype(int)
            p2 = (c + Ax + Ay).astype(int); p3 = (c - Ax + Ay).astype(int)
            plane = np.vstack([p0,p1,p2,p3])
            img_plane = canvas.copy()
            cv2.fillConvexPoly(img_plane, plane, (80,200,255))
            canvas[:] = cv2.addWeighted(img_plane, 0.35, canvas, 0.65, 0)
            cv2.polylines(canvas, [plane], True, (255,255,255), 1, cv2.LINE_AA)

            vb = np.array([end_b[0]-cx, end_b[1]-cy], np.float32)
            len_b = float(np.linalg.norm(vb))
            BLACK = (0,0,0)
            corners = [p0.astype(np.int32), p1.astype(np.int32),
                       p2.astype(np.int32), p3.astype(np.int32)]
            if len_b < 4:
                for pt in corners:
                    cv2.circle(canvas, tuple(pt), 3, BLACK, -1, cv2.LINE_AA)
            else:
                n_vec = (vb/len_b)*(len_b*1.00)
                for pt in corners:
                    end_pt = (pt.astype(np.float32) + n_vec).astype(np.int32)
                    cv2.arrowedLine(canvas, tuple(pt), tuple(end_pt), BLACK, 2, cv2.LINE_AA, tipLength=0.18)

            # draw legend axis
            ypr_txt = f"yaw:{yaw:+.1f}  pitch:{pitch:+.1f}  roll:{roll:+.1f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale, thick = 0.7, 2
            (text_size, _) = cv2.getTextSize(ypr_txt, font, scale, thick)
            tw, th = text_size
            pad = 8
            x_text, y_baseline = 16, Himg - 12
            x0, y0 = x_text - pad, y_baseline - th - pad
            x1, y1 = x_text + tw + pad, y_baseline + pad

            AXIS_SIZE = 36
            lx = 18 + int(AXIS_SIZE * 1.0)
            ly = max(42 + AXIS_SIZE, y0 - 8 - AXIS_SIZE)

            model.draw_axis(canvas, yaw, pitch, roll, tdx=lx, tdy=ly, size=AXIS_SIZE)

        # text and bg
        ypr_txt = f"yaw:{yaw:+.1f}  pitch:{pitch:+.1f}  roll:{roll:+.1f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thick = 0.7, 2
        (x_text, y_baseline) = (16, Himg - 12)

        (text_size, _) = cv2.getTextSize(ypr_txt, font, scale, thick)
        tw, th = text_size
        pad = 8
        x0, y0 = x_text - pad, y_baseline - th - pad
        x1, y1 = x_text + tw + pad, y_baseline + pad

        bg = canvas.copy()
        cv2.rectangle(bg, (x0, y0), (x1, y1), (0, 0, 0), -1)
        canvas[:] = cv2.addWeighted(bg, 0.35, canvas, 0.65, 0)
        cv2.putText(canvas, ypr_txt, (x_text, y_baseline), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    # 2. phone and hands
    det = detect_images(
        image_paths=[path],
        yolo_weights="yolov8n.pt",
        phone_conf=phone_conf,
        max_hands=2,
        save_json_path=None,
        yolo_device=yolo_device,
        yolo_half=yolo_half
    )
    phone_result = compute_phone_use(
        detections_or_json=det,
        viz_dir=None,
        save_json_path=None,
        save_csv_path=None
    )[0]
    entry = det[0]

    for x,y,w,h,conf in entry.get("phone_boxes", []):
        cv2.rectangle(canvas, (int(x),int(y)), (int(x+w),int(y+h)), (0,255,0), 2)
        cv2.putText(canvas, f"phone {conf:.2f}", (int(x),max(0,int(y)-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 1, cv2.LINE_AA)
    for hnd in entry.get("hands", []):
        if "bbox" in hnd:
            bx,by,bw,bh = hnd["bbox"]
            cv2.rectangle(canvas, (int(bx),int(by)), (int(bx+bw),int(by+bh)), (255,0,0), 2)
        for (hx,hy) in hnd.get("landmarks", []):
            cv2.circle(canvas, (int(hx),int(hy)), 2, (255,0,0), -1)

    dbg = phone_result.get("debug") or {}
    cxcy = dbg.get("phone_center"); hp_pt = dbg.get("nearest_hand_point")
    if cxcy and None not in cxcy:
        cv2.circle(canvas, (int(cxcy[0]), int(cxcy[1])), 4, (0,255,0), -1)
    if hp_pt and None not in hp_pt:
        cv2.circle(canvas, (int(hp_pt[0]), int(hp_pt[1])), 4, (255,0,0), -1)
    if cxcy and hp_pt and None not in cxcy and None not in hp_pt:
        cv2.line(canvas, (int(cxcy[0]), int(cxcy[1])), (int(hp_pt[0]), int(hp_pt[1])), (0,255,255), 2)

    # 3. eyes and ear
    earL=earR=earM=p_eye = 0.0
    eyes_ok = False
    with mp_fm.FaceMesh(static_image_mode=True, refine_landmarks=True,
                        max_num_faces=1, min_detection_confidence=0.5) as fm:
        res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks:
        lms = res.multi_face_landmarks[0].landmark
        pts = [[float(pt.x*Wimg), float(pt.y*Himg)] for pt in lms]
        L6 = _eye6(pts, LEFT_EYE)
        R6 = _eye6(pts, RIGHT_EYE)
        earL = _ear_from6(L6)
        earR = _ear_from6(R6)
        earM = 0.5*(earL+earR)
        p_eye = _ear_to_prob(earM, A_THRESH, B_THRESH)
        eyes_ok = True

        def draw_eye(pts6, color):
            p1,p2,p3,p4,p5,p6 = pts6
            for (x,y) in pts6:
                cv2.circle(canvas, (int(x),int(y)), 2, color, -1, cv2.LINE_AA)
            def L(a,b): cv2.line(canvas, (int(a[0]),int(a[1])), (int(b[0]),int(b[1])), color, 1, cv2.LINE_AA)
            L(p1,p4); L(p2,p6); L(p3,p5)
        draw_eye(L6, (0,255,0))
        draw_eye(R6, (0,200,255))

    # compute H, D, E, A
    if (yaw is None or pitch is None) or (not eyes_ok):
        H_score = 0.0
        E_score = 0.0
        P_phone = phone_result.get("p_phone_use", 0.0)
        D_score = 1.0 - P_phone
        A = 0.0
        wH=wE=wD=0.0
        gD=gE=0.0; C_close = 1.0 - E_score
    else:
        # H
        H_score = _head_pose_score(yaw_deg=yaw, pitch_deg=pitch, alpha=22.0, beta=9.0, gamma=8.0)
        # D (=1-P), E
        P_phone = phone_result.get("p_phone_use", 0.0)
        phones = entry.get("phone_boxes", [])
        hands = entry.get("hands", [])
        if (not phones) or (not hands):
            D_score = 1.0
        else:
            D_score = max(0.0, min(1.0, 1.0 - P_phone))
        E_score = max(0.0, min(1.0, p_eye))

        # basic weights
        wH0, wD0, wE0 = 0.70, 0.15, 0.15

        # risk probs: P=phone, C=close eyes
        P = 1.0 - D_score
        C_close = 1.0 - E_score

        # internal polarization
        qH = 2.0
        qD = 4.0
        qE = 4.0
        r = 6.0

        sH = wH0 * (1.0 - max(P, C_close)) ** qH
        sD = wD0 * (P ** qD) * ((1.0 - C_close) ** r)
        sE = wE0 * (C_close ** qE) * ((1.0 - P) ** r)

        S = sH + sD + sE + 1e-12
        wH, wD, wE = sH / S, sD / S, sE / S

        # final A
        A = wH * H_score + wE * E_score + wD * D_score
        A = float(np.clip(A, 0.0, 1.0))
    # top left panel
    yaw_str = _fmt_angle(yaw)
    pitch_str = _fmt_angle(pitch)
    roll_str = _fmt_angle(roll)

    lines = [
        f"H={H_score:.2f} (yaw={yaw_str}, pitch={pitch_str}, roll={roll_str})",
        f"D={D_score:.2f}  P_phone={P_phone:.2f}  C(close)={C_close:.2f}",
        f"E={E_score:.2f}  EAR_L={earL:.3f}  EAR_R={earR:.3f}  EAR_M={earM:.3f}",
        f"wH={wH:.2f}  wE={wE:.2f}  wD={wD:.2f}  P={P:.2f}  C={C_close:.2f}",
        f"A={A:.2f}"
    ]

    _put_panel(canvas, lines, org=(12, 30), line_h=26, color=(255,255,255))

    # pulse bar
    _draw_pulse_bar(canvas, A)

    # save viz
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(OUT_DIR) / (Path(path).stem + "_all.jpg"))
    cv2.imwrite(out_path, canvas)

    # struct output
    out_rec = {
        "image_path": path,
        "yaw": yaw, "pitch": pitch, "roll": roll,
        "H": float(H_score), "D": float(D_score), "E": float(E_score), "A": float(A),
        "P_phone": float(P_phone), "C_close": float(C_close),
        "wH": float(wH), "wE": float(wE), "wD": float(wD),
        "viz_path": out_path
    }
    # debug info
    dbg = phone_result.get("debug") or {}
    out_rec.update({
        "d_norm": dbg.get("d_norm", None),
        "scale_value": dbg.get("scale_value", None),
        "scale_src": dbg.get("scale_src", None),
        "overlap": dbg.get("overlap", None),
        "phone_conf": dbg.get("phone_conf", None),
    })
    return out_rec, canvas


def main():
    exts = {".jpg",".jpeg",".png",".bmp",".webp"}
    paths = sorted([str(p) for p in Path(INPUT_DIR).glob("*") if p.suffix.lower() in exts])

    if not paths:
        print(f"[WARN] Input folder is empty: {INPUT_DIR}")
        return

    results = []
    for p in paths:
        rec, _ = process_one_image(p)
        if rec: results.append(rec)

    if results:
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader(); w.writerows(results)
        print(f"[Done] Processed {len(results)} images; Output: {OUT_DIR}/  Summary: {OUT_JSON}, {OUT_CSV}")
    else:
        print("[INFO] No valid results.")


if __name__ == "__main__":
    main()