from __future__ import annotations
import argparse
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from detect_and_save import _detect_phones_yolo, _detect_hands_mediapipe
from compute_phone_use import compute_phone_use

import mediapipe as mp
from sixdrepnet import SixDRepNet

mp_fd = mp.solutions.face_detection
mp_fm = mp.solutions.face_mesh

# default config
DEFAULT_PHONE_CONF = 0.25
DEFAULT_SAMPLE_EVERY = 2 # skip frames to speed up
SMOOTH_ALPHA = 0.35 # ema alpha

# color helpers
RED_RANGE = ((0, 0, 160), (60, 60, 255))
GREEN_RANGE = ((0, 160, 0), (60, 255, 60))
BLUE_RANGE = ((160, 0, 0), (255, 60, 60))


def _mask_color(img, low, high):
    return cv2.inRange(img, np.array(low, np.uint8), np.array(high, np.uint8))


def _furthest_from(origin, pts):
    if pts.size == 0:
        return None
    ox, oy = origin
    d2 = (pts[:, 0] - ox) ** 2 + (pts[:, 1] - oy) ** 2
    j = int(np.argmax(d2))
    return (int(pts[j, 0]), int(pts[j, 1]))


def _axis_endpoint(axis_overlay, origin, color_range):
    mask = _mask_color(axis_overlay, color_range[0], color_range[1])
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], 1)
    ox, oy = origin
    keep = ((pts[:, 0] - ox) ** 2 + (pts[:, 1] - oy) ** 2) > 9
    pts = pts[keep]
    return _furthest_from(origin, pts) if pts.size else None


def _put_panel(img, lines, org=(12, 28), line_h=24, color=(255, 255, 255)):
    x, y = org
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] for t in lines) + 24
    h = line_h * len(lines) + 20
    bg = img.copy()
    cv2.rectangle(bg, (x - 10, y - 22), (x - 10 + w, y - 22 + h), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(bg, 0.35, img, 0.65, 0)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x, y + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


# ear geometry tools
LEFT_EYE = dict(H=(33, 133), V1=(159, 145), V2=(158, 153))
RIGHT_EYE = dict(H=(362, 263), V1=(386, 374), V2=(385, 380))


def _euclid(p, q):
    return float(math.hypot(p[0] - q[0], p[1] - q[1]))


def _eye6(pts, cfg):
    p1, p4 = cfg["H"]
    a1, b1 = cfg["V1"]
    a2, b2 = cfg["V2"]
    return [pts[p1], pts[a1], pts[a2], pts[p4], pts[b2], pts[b1]]


def _ear_from6(ps):
    p1, p2, p3, p4, p5, p6 = ps
    den = 2.0 * _euclid(p1, p4)
    if den <= 1e-6:
        return 0.0
    return float((_euclid(p2, p6) + _euclid(p3, p5)) / den)


A_THRESH = 0.12
B_THRESH = 0.24


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def _ear_to_prob(ear, a, b):
    if ear <= a:
        return 0.0
    if ear >= b:
        return 1.0
    t = (ear - a) / (b - a)
    t = t ** 0.7 # temperature adjustment
    return float(_smootherstep(t))


# H: head pose score
def _head_pose_score(yaw_deg: float, pitch_deg: float, alpha=22.0, beta=16.0, gamma=8.0) -> float:
    if yaw_deg is None or pitch_deg is None:
        return 0.0
    a = math.sqrt((abs(yaw_deg) / alpha) ** 2 + (abs(pitch_deg) / beta) ** 2)
    return 1.0 / (1.0 + math.exp(-gamma * (1.0 - a)))


# ema smoother
class EMASmoother:
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.val: Optional[float] = None

    def update(self, x: Optional[float]) -> Optional[float]:
        if x is None:
            return self.val
        self.val = x if self.val is None else self.alpha * x + (1 - self.alpha) * self.val
        return self.val


# draw pulse bar
def _draw_pulse_bar(img, A, right_margin=20, width=24, top_margin=20, bottom_margin=40):
    H, W = img.shape[:2]
    A = float(max(0.0, min(1.0, A)))
    bar_h = H - top_margin - bottom_margin
    x0 = W - right_margin - width
    x1 = W - right_margin
    y0 = top_margin
    y1 = top_margin + bar_h

    bg = img.copy()
    cv2.rectangle(bg, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(bg, 0.35, img, 0.65, 0)

    full_grad = np.zeros((bar_h, width, 3), dtype=np.uint8)
    for r in range(bar_h):
        t = r / max(1, bar_h - 1)
        if t < 0.5:
            u = t / 0.5
            color = (0, 255, int(255 * u))
        else:
            u = (t - 0.5) / 0.5
            color = (0, int(255 * (1 - u)), 255)
        full_grad[r, :, :] = color

    fill_h = int(bar_h * A)
    if fill_h > 0:
        grad_slice = full_grad[bar_h - fill_h: bar_h, :, :]
        img[y1 - fill_h:y1, x0:x1] = grad_slice

    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 2, cv2.LINE_AA)
    txt = f"A={A:.2f}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cy = int((y0 + y1) / 2 + th / 2)
    cv2.putText(img, txt, (x0 - tw - 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


# face detection helpers
def _face_bbox(img_bgr, fd_model) -> Optional[Tuple[int, int, int, int]]:
    res = fd_model.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return None
    h, w = img_bgr.shape[:2]
    det = max(res.detections, key=lambda d: d.score[0] if d.score else 0.0)
    bb = det.location_data.relative_bounding_box
    x1 = int(max(0, bb.xmin * w))
    y1 = int(max(0, bb.ymin * h))
    x2 = int(min(w - 1, (bb.xmin + bb.width) * w))
    y2 = int(min(h - 1, (bb.ymin + bb.height) * h))
    if x2 <= x1 or y2 <= y1:
        return None
    bw, bh = x2 - x1, y2 - y1
    mx = int(0.10 * bw)
    my = int(0.10 * bh)
    return [max(0, x1 - mx), max(0, y1 - my), min(w - 1, x2 + mx), min(h - 1, y2 + my)]


def _nose_tip(img_bgr, bbox, face_mesh) -> Optional[Tuple[int, int]]:
    x1, y1, x2, y2 = bbox
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    res = face_mesh.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lms = res.multi_face_landmarks[0].landmark
    nose = lms[1]
    nx = int(x1 + nose.x * (x2 - x1))
    ny = int(y1 + nose.y * (y2 - y1))
    h, w = img_bgr.shape[:2]
    if 0 <= nx < w and 0 <= ny < h:
        return (nx, ny)
    return None


# process single frame
def process_frame(frame_bgr: np.ndarray,
                  models: Dict[str, object],
                  smoothers: Dict[str, EMASmoother],
                  phone_conf: float = DEFAULT_PHONE_CONF,
                  do_infer: bool = True):
    Himg, Wimg = frame_bgr.shape[:2]
    canvas = frame_bgr.copy()

    yaw = pitch = roll = None
    H_score = D_score = E_score = A_raw = 0.0
    P_phone = 0.0
    C_close = 1.0
    wH = wD = wE = 0.0
    P = 0.0
    eyes_ok = False

    if do_infer:
        # 1. head pose
        bbox = _face_bbox(frame_bgr, models["fd"])
        if bbox:
            x1, y1, x2, y2 = bbox
            nose = _nose_tip(frame_bgr, bbox, models["face_mesh_roi"]) or ((x1 + x2) // 2, (y1 + y2) // 2)
            cx, cy = nose
            face = frame_bgr[y1:y2, x1:x2]
            pitch_, yaw_, roll_ = models["repnet"].predict(face)
            pitch = float(np.squeeze(pitch_))
            yaw = float(np.squeeze(yaw_))
            roll = float(np.squeeze(roll_))

            axis_overlay = np.zeros_like(frame_bgr)
            axis_len_face = int(0.55 * (x2 - x1))
            models["repnet"].draw_axis(axis_overlay, yaw, pitch, roll, tdx=cx, tdy=cy, size=axis_len_face)
            end_r = _axis_endpoint(axis_overlay, (cx, cy), RED_RANGE)
            end_g = _axis_endpoint(axis_overlay, (cx, cy), GREEN_RANGE)
            end_b = _axis_endpoint(axis_overlay, (cx, cy), BLUE_RANGE)
            if end_r and end_g and end_b:
                vx = np.array([end_r[0] - cx, end_r[1] - cy], np.float32)
                vy = np.array([end_g[0] - cx, end_g[1] - cy], np.float32)
                len_x = float(np.linalg.norm(vx))
                len_y = float(np.linalg.norm(vy))
                Ax = (vx / (len_x + 1e-12)) * (len_x * 0.7)
                Ay = (vy / (len_y + 1e-12)) * (len_y * 0.7)
                c = np.array([cx, cy], np.float32)
                p0 = (c - Ax - Ay).astype(int); p1 = (c + Ax - Ay).astype(int)
                p2 = (c + Ax + Ay).astype(int); p3 = (c - Ax + Ay).astype(int)
                plane = np.vstack([p0, p1, p2, p3])
                img_plane = canvas.copy()
                cv2.fillConvexPoly(img_plane, plane, (80, 200, 255))
                canvas[:] = cv2.addWeighted(img_plane, 0.35, canvas, 0.65, 0)
                cv2.polylines(canvas, [plane], True, (255, 255, 255), 1, cv2.LINE_AA)

                vb = np.array([end_b[0] - cx, end_b[1] - cy], np.float32)
                len_b = float(np.linalg.norm(vb))
                BLACK = (0, 0, 0)
                corners = [p0.astype(np.int32), p1.astype(np.int32),
                           p2.astype(np.int32), p3.astype(np.int32)]
                if len_b < 4:
                    for pt in corners:
                        cv2.circle(canvas, tuple(pt), 3, BLACK, -1, cv2.LINE_AA)
                else:
                    n_vec = (vb / len_b) * (len_b * 1.00)
                    for pt in corners:
                        end_pt = (pt.astype(np.float32) + n_vec).astype(np.int32)
                        cv2.arrowedLine(canvas, tuple(pt), tuple(end_pt), BLACK, 2, cv2.LINE_AA, tipLength=0.18)

                # draw axis legend
                ypr_txt = f"yaw:{yaw:+.1f}  pitch:{pitch:+.1f}  roll:{roll:+.1f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale, thick = 0.7, 2
                (text_size, _) = cv2.getTextSize(ypr_txt, font, scale, thick)
                tw, th = text_size
                pad = 8
                x_text, y_baseline = 16, Himg - 12
                x0, y0 = x_text - pad, y_baseline - th - pad
                x1b, y1b = x_text + tw + pad, y_baseline + pad
                bg = canvas.copy()
                cv2.rectangle(bg, (x0, y0), (x1b, y1b), (0, 0, 0), -1)
                canvas[:] = cv2.addWeighted(bg, 0.35, canvas, 0.65, 0)
                AXIS_SIZE = 36
                lx = 18 + int(AXIS_SIZE * 1.0)
                ly = max(42 + AXIS_SIZE, y0 - 8 - AXIS_SIZE)
                models["repnet"].draw_axis(canvas, yaw, pitch, roll, tdx=lx, tdy=ly, size=AXIS_SIZE)
                cv2.putText(canvas, ypr_txt, (x_text, y_baseline), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        # 2. phone and hands
        phones = _detect_phones_yolo(models["yolo"], frame_bgr, conf_thres=phone_conf,
                                     device=models["yolo_device"], half=models["yolo_half"])
        hands = _detect_hands_mediapipe(frame_bgr, max_num_hands=2)
        entry = {
            "image_path": "video_frame",
            "width": Wimg,
            "height": Himg,
            "phone_boxes": phones,
            "hands": hands,
        }
        phone_result = compute_phone_use([entry], phone_conf=phone_conf,
                                         low_conf_downweight=0.75, overlap_gamma=0.7)[0]
        P_phone = phone_result.get("p_phone_use", 0.0)
        for x, y, w, h, conf in entry.get("phone_boxes", []):
            cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
            cv2.putText(canvas, f"phone {conf:.2f}", (int(x), max(0, int(y) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        for hnd in entry.get("hands", []):
            if "bbox" in hnd:
                bx, by, bw, bh = hnd["bbox"]
                cv2.rectangle(canvas, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (255, 0, 0), 2)
            for (hx, hy) in hnd.get("landmarks", []):
                cv2.circle(canvas, (int(hx), int(hy)), 2, (255, 0, 0), -1)
        dbg = phone_result.get("debug") or {}
        cxcy = dbg.get("phone_center")
        hp_pt = dbg.get("nearest_hand_point")
        if cxcy and None not in cxcy:
            cv2.circle(canvas, (int(cxcy[0]), int(cxcy[1])), 4, (0, 255, 0), -1)
        if hp_pt and None not in hp_pt:
            cv2.circle(canvas, (int(hp_pt[0]), int(hp_pt[1])), 4, (255, 0, 0), -1)
        if cxcy and hp_pt and None not in cxcy and None not in hp_pt:
            cv2.line(canvas, (int(cxcy[0]), int(cxcy[1])), (int(hp_pt[0]), int(hp_pt[1])), (0, 255, 255), 2)

        # 3. eyes
        res = models["face_mesh_eyes"].process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            lms = res.multi_face_landmarks[0].landmark
            pts = [[float(pt.x * Wimg), float(pt.y * Himg)] for pt in lms]
            L6 = _eye6(pts, LEFT_EYE)
            R6 = _eye6(pts, RIGHT_EYE)
            earL = _ear_from6(L6)
            earR = _ear_from6(R6)
            earM = 0.5 * (earL + earR)
            E_score = max(0.0, min(1.0, _ear_to_prob(earM, A_THRESH, B_THRESH)))
            eyes_ok = True

            def draw_eye(pts6, color):
                p1, p2, p3, p4, p5, p6 = pts6
                for (x, y) in pts6:
                    cv2.circle(canvas, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)
                def L(a, b):
                    cv2.line(canvas, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 1, cv2.LINE_AA)
                L(p1, p4); L(p2, p6); L(p3, p5)

            draw_eye(L6, (0, 255, 0))
            draw_eye(R6, (0, 200, 255))

        # compute scores with dynamic weights
        if (yaw is None or pitch is None) or (not eyes_ok):
            H_score = 0.0
            E_score = 0.0
            D_score = 1.0 - P_phone
            A_raw = 0.0
            wH = wE = wD = 0.0
            C_close = 1.0 - E_score
            P = 1.0 - D_score
        else:
            H_score = _head_pose_score(yaw_deg=yaw, pitch_deg=pitch, alpha=22.0, beta=9.0, gamma=8.0)
            phones = entry.get("phone_boxes", [])
            hands = entry.get("hands", [])
            if (not phones) or (not hands):
                D_score = 1.0
            else:
                D_score = max(0.0, min(1.0, 1.0 - P_phone))
            P = 1.0 - D_score
            C_close = 1.0 - E_score

            wH0, wD0, wE0 = 0.70, 0.15, 0.15
            qH, qD, qE, r = 2.0, 6.0, 6.0, 6.0
            sH = wH0 * (1.0 - max(P, C_close)) ** qH
            sD = wD0 * (P ** qD) * ((1.0 - C_close) ** r)
            sE = wE0 * (C_close ** qE) * ((1.0 - P) ** r)
            S = sH + sD + sE + 1e-12
            wH, wD, wE = sH / S, sD / S, sE / S
            A_raw = wH * H_score + wE * E_score + wD * D_score
            A_raw = float(np.clip(A_raw, 0.0, 1.0))

    # temporal smoothing
    A_smooth = smoothers["A"].update(A_raw)
    H_smooth = smoothers["H"].update(H_score)
    D_smooth = smoothers["D"].update(D_score)
    E_smooth = smoothers["E"].update(E_score)

    # visualization
    yaw_str = "NA" if yaw is None else f"{yaw:+.1f}"
    pitch_str = "NA" if pitch is None else f"{pitch:+.1f}"
    roll_str = "NA" if roll is None else f"{roll:+.1f}"
    lines = [
        f"H(raw={H_score:.2f}/ema={H_smooth or 0:.2f}) yaw={yaw_str} pitch={pitch_str} roll={roll_str}",
        f"D(raw={D_score:.2f}/ema={D_smooth or 0:.2f})  P_phone={P_phone:.2f}",
        f"E(raw={E_score:.2f}/ema={E_smooth or 0:.2f})  C(close)={C_close:.2f}",
        f"wH={wH:.2f} wE={wE:.2f} wD={wD:.2f}  P={P:.2f} C={C_close:.2f}",
        f"A(raw={A_raw:.2f}/ema={A_smooth or 0:.2f})"
    ]
    _put_panel(canvas, lines, org=(12, 30), line_h=26, color=(255, 255, 255))
    _draw_pulse_bar(canvas, A_smooth or 0.0)

    return canvas, {
        "A_raw": A_raw,
        "A_smooth": A_smooth,
        "H_raw": H_score,
        "H_smooth": H_smooth,
        "D_raw": D_score,
        "D_smooth": D_smooth,
        "E_raw": E_score,
        "E_smooth": E_smooth,
    }


def main():
    parser = argparse.ArgumentParser(description="EduPulse video attention (single person)")
    parser.add_argument("--source", default="0", help="video path or camera index")
    parser.add_argument("--source-dir", default=None, help="folder with videos for batch processing")
    parser.add_argument("--output", default=None, help="output path for single video")
    parser.add_argument("--output-dir", default=None, help="output folder for batch processing")
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY, help="inference interval")
    parser.add_argument("--phone-conf", type=float, default=DEFAULT_PHONE_CONF, help="phone detection threshold")
    parser.add_argument("--yolo-device", default="cuda:0", help="device for yolo")
    parser.add_argument("--no-half", action="store_true", help="disable fp16 for yolo")
    parser.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                        help="rotate input frames")
    args = parser.parse_args()

    # init models
    fd_model = mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    # init two facemesh instances: one for roi nose, one for eyes
    face_mesh_roi = mp_fm.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                   max_num_faces=1, min_detection_confidence=0.5,
                                   min_tracking_confidence=0.5)
    face_mesh_eyes = mp_fm.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                    max_num_faces=1, min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)
    repnet = SixDRepNet()
    from ultralytics import YOLO
    yolo_model = YOLO("yolov8n.pt")

    models = {
        "fd": fd_model,
        "face_mesh_roi": face_mesh_roi,
        "face_mesh_eyes": face_mesh_eyes,
        "repnet": repnet,
        "yolo": yolo_model,
        "yolo_device": args.yolo_device,
        "yolo_half": not args.no_half,
    }

    def run_stream(source, output_path=None):
        src_display = source
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"[ERR] Cannot open video source: {src_display}")

        smoothers = {k: EMASmoother(SMOOTH_ALPHA) for k in ["A", "H", "D", "E"]}
        writer = None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if args.rotate:
                if args.rotate == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif args.rotate == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif args.rotate == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if args.sample_every <= 1:
                do_infer = True
            else:
                do_infer = (frame_idx % args.sample_every == 1)
            canvas, _ = process_frame(frame, models, smoothers, phone_conf=args.phone_conf, do_infer=do_infer)

            if output_path:
                if writer is None:
                    H, W = canvas.shape[:2]
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
                writer.write(canvas)

            cv2.imshow("EduPulse-Video", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), 27]:
                break

        cap.release()
        if writer:
            writer.release()

    # batch processing
    if args.source_dir:
        if args.output and args.source_dir:
            raise SystemExit("[ERR] Batch mode (--source-dir) requires --output-dir, not --output")
        folder = Path(args.source_dir)
        if not folder.is_dir():
            raise SystemExit(f"[ERR] Invalid directory: {folder}")
        video_exts = {".mp4", ".mov", ".avi", ".mkv", ".flv", ".wmv"}
        sources = sorted([p for p in folder.iterdir() if p.suffix.lower() in video_exts and p.is_file()])
        if not sources:
            raise SystemExit(f"[ERR] No video files found in: {folder}")

        out_dir = None
        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

        for p in sources:
            out_path = str(out_dir / f"{p.stem}_viz.mp4") if out_dir else None
            print(f"[INFO] Processing: {p}")
            run_stream(str(p), out_path)
    else:
        run_stream(args.source, args.output)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()