import os
import cv2
import numpy as np
import mediapipe as mp
from sixdrepnet import SixDRepNet

# adjustable params
IMAGE_PATH = None
FACE_MARGIN = 0.10

# dynamic scaling
SCALE_X = 0.7
SCALE_Y = 0.7
NORMAL_SCALE = 1.00

# legend settings
DRAW_LEGEND = True
LEGEND_SIZE = 36
LEGEND_MARGIN_X = 18
LEGEND_MARGIN_Y = 42
LEGEND_BG_ALPHA = 0.35

# color ranges for axis detection
RED_RANGE = ((0, 0, 160), (60, 60, 255))
GREEN_RANGE = ((0, 160, 0), (60, 255, 60))
BLUE_RANGE = ((160, 0, 0), (255, 60, 60))

mp_fd = mp.solutions.face_detection
mp_fm = mp.solutions.face_mesh

def choose_image_via_dialog():
    try:
        import tkinter as tk
        from tkinter import filedialog
        tk.Tk().withdraw()
        p = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.webp"), ("All files","*.*")]
        )
        return p or None
    except Exception:
        return None

# return face bbox [x1,y1,x2,y2] with margin
def detect_face_bbox(img_bgr):
    h, w = img_bgr.shape[:2]
    with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        res = fd.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return None
    det = max(res.detections, key=lambda d: d.score[0] if d.score else 0.0)
    bb = det.location_data.relative_bounding_box
    x1 = int(max(0, bb.xmin * w)); y1 = int(max(0, bb.ymin * h))
    x2 = int(min(w-1, (bb.xmin + bb.width) * w))
    y2 = int(min(h-1, (bb.ymin + bb.height) * h))
    if x2 <= x1 or y2 <= y1:
        return None
    bw, bh = x2 - x1, y2 - y1
    mx = int(FACE_MARGIN * bw); my = int(FACE_MARGIN * bh)
    return [max(0, x1 - mx), max(0, y1 - my), min(w - 1, x2 + mx), min(h - 1, y2 + my)]

# get nose tip (index 1) from roi
def get_nose_tip_from_roi(img_bgr, bbox):
    x1, y1, x2, y2 = bbox
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    with mp_fm.FaceMesh(
        static_image_mode=True,
        refine_landmarks=True,
        max_num_faces=1,
        min_detection_confidence=0.5
    ) as fm:
        res = fm.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lms = res.multi_face_landmarks[0].landmark
    nose = lms[1] # index for nose tip
    nx = int(x1 + nose.x * (x2 - x1))
    ny = int(y1 + nose.y * (y2 - y1))
    h, w = img_bgr.shape[:2]
    if 0 <= nx < w and 0 <= ny < h:
        return (nx, ny)
    return None

def _mask_color(img, low, high):
    return cv2.inRange(img, np.array(low, np.uint8), np.array(high, np.uint8))

def _furthest_from(origin, pts):
    if pts.size == 0:
        return None
    ox, oy = origin
    d2 = (pts[:, 0] - ox) ** 2 + (pts[:, 1] - oy) ** 2
    j = int(np.argmax(d2))
    return (int(pts[j, 0]), int(pts[j, 1]))

# find endpoint of axis by color
def _axis_endpoint(axis_overlay, origin, color_range):
    mask = _mask_color(axis_overlay, color_range[0], color_range[1])
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], 1)
    ox, oy = origin
    keep = ((pts[:, 0] - ox) ** 2 + (pts[:, 1] - oy) ** 2) > 9 # ignore center pixels
    pts = pts[keep]
    return _furthest_from(origin, pts) if pts.size else None

def main():
    path = IMAGE_PATH or choose_image_via_dialog()
    if not path or not os.path.exists(path):
        print("No image selected."); return

    img = cv2.imread(path)
    if img is None:
        print("Failed to read image."); return

    bbox = detect_face_bbox(img)
    if not bbox:
        print("No face detected."); return
    x1, y1, x2, y2 = bbox
    face_w, face_h = (x2 - x1), (y2 - y1)

    # use nose as center if possible, else bbox center
    nose = get_nose_tip_from_roi(img, bbox)
    if nose is not None:
        cx, cy = nose
    else:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    # run model on face crop
    face = img[y1:y2, x1:x2]
    model = SixDRepNet()
    pitch, yaw, roll = model.predict(face)
    pitch = float(np.squeeze(pitch)); yaw = float(np.squeeze(yaw)); roll = float(np.squeeze(roll))

    # draw axis on overlay to find endpoints
    axis_overlay = np.zeros_like(img)
    axis_len_face = int(0.55 * face_w)
    model.draw_axis(axis_overlay, yaw, pitch, roll, tdx=cx, tdy=cy, size=axis_len_face)

    end_r = _axis_endpoint(axis_overlay, (cx, cy), RED_RANGE)
    end_g = _axis_endpoint(axis_overlay, (cx, cy), GREEN_RANGE)
    end_b = _axis_endpoint(axis_overlay, (cx, cy), BLUE_RANGE)
    if (end_r is None) or (end_g is None) or (end_b is None):
        print("Failed to find axis endpoints (try loosening color ranges)."); return

    # build plane from red/green axes
    vx = np.array([end_r[0] - cx, end_r[1] - cy], dtype=np.float32) # red vector
    vy = np.array([end_g[0] - cx, end_g[1] - cy], dtype=np.float32) # green vector
    len_x = float(np.linalg.norm(vx))
    len_y = float(np.linalg.norm(vy))

    Ax = (vx / (len_x + 1e-12)) * (len_x * SCALE_X)
    Ay = (vy / (len_y + 1e-12)) * (len_y * SCALE_Y)

    c = np.array([cx, cy], dtype=np.float32)
    p0 = (c - Ax - Ay).astype(int)
    p1 = (c + Ax - Ay).astype(int)
    p2 = (c + Ax + Ay).astype(int)
    p3 = (c - Ax + Ay).astype(int)
    plane = np.vstack([p0, p1, p2, p3])

    # draw semi-transparent plane
    img_plane = img.copy()
    cv2.fillConvexPoly(img_plane, plane, (80, 200, 255))
    img = cv2.addWeighted(img_plane, 0.35, img, 0.65, 0)
    cv2.polylines(img, [plane], True, (255, 255, 255), 1, cv2.LINE_AA)

    # draw normal vectors (black)
    vb = np.array([end_b[0] - cx, end_b[1] - cy], dtype=np.float32) # blue vector
    len_b = float(np.linalg.norm(vb))
    BLACK = (0, 0, 0)
    corners = [p0.astype(np.int32), p1.astype(np.int32),
               p2.astype(np.int32), p3.astype(np.int32)]

    if len_b < 4:
        # facing camera, just draw dots
        for pt in corners:
            cv2.circle(img, tuple(pt), 3, BLACK, -1, cv2.LINE_AA)
    else:
        n_vec = (vb / len_b) * (len_b * NORMAL_SCALE)
        for pt in corners:
            end_pt = (pt.astype(np.float32) + n_vec).astype(np.int32)
            cv2.arrowedLine(img, tuple(pt), tuple(end_pt), BLACK, 2, cv2.LINE_AA, tipLength=0.18)

    # draw legend in bottom-left
    if DRAW_LEGEND:
        H, W = img.shape[:2]
        lx = int(LEGEND_MARGIN_X + LEGEND_SIZE * 1.0)
        ly = int(H - LEGEND_MARGIN_Y - LEGEND_SIZE * 0.2)
        if LEGEND_BG_ALPHA > 0:
            pad = int(LEGEND_SIZE * 1.2)
            x0 = max(0, lx - pad); y0 = max(0, ly - pad)
            x1b = min(W - 1, lx + pad); y1b = min(H - 1, ly + pad)
            bg = img.copy()
            cv2.rectangle(bg, (x0, y0), (x1b, y1b), (0, 0, 0), -1)
            img = cv2.addWeighted(bg, LEGEND_BG_ALPHA, img, 1 - LEGEND_BG_ALPHA, 0)
        model.draw_axis(img, yaw, pitch, roll, tdx=lx, tdy=ly, size=LEGEND_SIZE)

    # draw angle text
    txt = f"yaw:{yaw:+.1f}  pitch:{pitch:+.1f}  roll:{roll:+.1f}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    bar = img.copy()
    cv2.rectangle(bar, (8, 8), (8 + tw + 20, 8 + th + 20), (0, 0, 0), -1)
    img = cv2.addWeighted(bar, 0.35, img, 0.65, 0)
    cv2.putText(img, txt, (18, 8 + th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # show result
    cv2.namedWindow("6DRepNet: plane + normal (nose-centered)", cv2.WINDOW_NORMAL)
    sc = min(1280 / img.shape[1], 720 / img.shape[0], 1.0)
    cv2.resizeWindow("6DRepNet: plane + normal (nose-centered)",
                     int(img.shape[1] * sc), int(img.shape[0] * sc))
    cv2.imshow("6DRepNet: plane + normal (nose-centered)", img)
    cv2.waitKey(0); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()