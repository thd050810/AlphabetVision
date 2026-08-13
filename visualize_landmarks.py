import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

HAND_SOLVER = mp_hands.Hands(
    static_image_mode        = True,
    max_num_hands            = 1,
    min_detection_confidence = 0.3,
)

# ── Màu sắc (BGR) ─────────────────────────────────────────────────────────────
COLOR_JOINT      = (255, 200,  50)   # vàng
COLOR_EDGE       = (100, 220, 100)   # xanh lá
COLOR_FINGERTIP  = ( 50, 100, 255)   # đỏ cam
COLOR_WRIST      = (255,  50,  50)   # xanh nhạt
COLOR_TEXT       = (255, 255, 255)   # trắng
COLOR_TEXT_BG    = (  0,   0,   0)   # đen (background chữ)
COLOR_ANGLE      = (200, 255, 200)   # xanh nhạt
COLOR_CURL       = (255, 200, 150)   # cam nhạt

FINGERTIPS = {4, 8, 12, 16, 20}

ANGLE_TRIPLES = [
    (1,2,3),(2,3,4),
    (5,6,7),(6,7,8),
    (9,10,11),(10,11,12),
    (13,14,15),(14,15,16),
    (17,18,19),(18,19,20),
]

FINGER_GROUPS = [
    (4,  1,  "Thumb"),
    (8,  5,  "Index"),
    (12, 9,  "Mid"),
    (16, 13, "Ring"),
    (20, 17, "Pinky"),
]

HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


# ── Feature helpers (giống extract.py) ────────────────────────────────────────
def angle_between(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def compute_angles(pts):
    angles = {}
    for prev, curr, nxt in ANGLE_TRIPLES:
        v1 = pts[prev] - pts[curr]
        v2 = pts[nxt]  - pts[curr]
        angles[curr] = angle_between(v1, v2)
    return angles


def compute_curl(pts):
    curl = {}
    wrist = pts[0]
    for tip_idx, mcp_idx, name in FINGER_GROUPS:
        d_tip = np.linalg.norm(pts[tip_idx] - wrist)
        d_mcp = np.linalg.norm(pts[mcp_idx] - wrist)
        curl[mcp_idx] = float(np.clip(d_tip / (d_mcp + 1e-6), 0.0, 2.0))
    return curl


# ── Draw helper ────────────────────────────────────────────────────────────────
def put_text_with_bg(img, text, pos, font_scale=0.45, thickness=1,
                     color=COLOR_TEXT, bg=COLOR_TEXT_BG):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x - 2, y - th - 2), (x + tw + 2, y + baseline), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def pixel_coords(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


# ── Main visualize ─────────────────────────────────────────────────────────────
def visualize(img_path: Path, out_path: Path, show_features: bool, show_window: bool):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"[ERROR] Không đọc được ảnh: {img_path}")
        sys.exit(1)

    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result  = HAND_SOLVER.process(img_rgb)

    canvas = img_bgr.copy()

    if not result.multi_hand_landmarks:
        print("[WARN] Không detect được bàn tay trong ảnh.")
        print("       Thử giảm min_detection_confidence hoặc crop ảnh gần tay hơn.")
        # Vẫn lưu ảnh gốc với thông báo
        put_text_with_bg(canvas, "No hand detected", (20, 40),
                         font_scale=1.0, thickness=2, color=(0, 0, 255))
        cv2.imwrite(str(out_path), canvas)
        print(f"[OUT] Đã lưu: {out_path}")
        if show_window:
            cv2.imshow("MediaPipe Landmarks", canvas)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    hand = result.multi_hand_landmarks[0]
    lms  = hand.landmark

    # Pixel coords
    px = [pixel_coords(lm, w, h) for lm in lms]

    # 3D coords để tính features
    pts3d = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)

    # ── Vẽ edges ──────────────────────────────────────────────────────────────
    for i, j in HAND_EDGES:
        cv2.line(canvas, px[i], px[j], COLOR_EDGE, 2, cv2.LINE_AA)

    # ── Vẽ joints ─────────────────────────────────────────────────────────────
    for idx, (x, y) in enumerate(px):
        if idx == 0:
            color, r = COLOR_WRIST, 8
        elif idx in FINGERTIPS:
            color, r = COLOR_FINGERTIP, 7
        else:
            color, r = COLOR_JOINT, 5

        cv2.circle(canvas, (x, y), r, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), r, (0, 0, 0), 1, cv2.LINE_AA)   # viền đen



    # ── Lưu kết quả ───────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"[OK]  Detect thành công — {len(lms)} landmarks")
    print(f"[OUT] Đã lưu: {out_path}")

    if show_window:
        cv2.imshow("MediaPipe Landmarks", canvas)
        print("      Nhấn phím bất kỳ để đóng cửa sổ...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Vẽ MediaPipe hand landmarks lên ảnh local"
    )
    parser.add_argument(
        "--img", type=str, required=True,
        help="Đường dẫn ảnh đầu vào (jpg/png/...)"
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Đường dẫn ảnh đầu ra (mặc định: <tên_ảnh>_landmarks.<ext>)"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Mở cửa sổ OpenCV xem kết quả ngay"
    )
    parser.add_argument(
        "--no-features", action="store_true",
        help="Chỉ vẽ skeleton, không hiện feature labels"
    )
    args = parser.parse_args()

    img_path = Path(args.img)
    if not img_path.exists():
        print(f"[ERROR] File không tồn tại: {img_path}")
        sys.exit(1)

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = img_path.parent / f"{img_path.stem}_landmarks{img_path.suffix}"

    visualize(
        img_path     = img_path,
        out_path     = out_path,
        show_features= not args.no_features,
        show_window  = args.show,
    )


if __name__ == "__main__":
    main()
