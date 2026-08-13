import argparse
import json
import time
from collections import deque, Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


# ══════════════════════════════════════════════════════════════════════════════
# GRAPH EDGES
# ══════════════════════════════════════════════════════════════════════════════
HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def build_edge_index():
    src, dst = [], []
    for i, j in HAND_EDGES:
        src += [i, j]; dst += [j, i]
    return torch.tensor([src, dst], dtype=torch.long)

EDGE_INDEX = build_edge_index()


# ══════════════════════════════════════════════════════════════════════════════
# MODELS (đồng bộ với train_v2.py)
# ══════════════════════════════════════════════════════════════════════════════

class GlobalFeatGAT(nn.Module):
    def __init__(self, in_channels=10, num_classes=24,
                 hidden=128, heads=8, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(in_channels,  hidden, heads=heads, dropout=dropout)
        self.bn1   = nn.BatchNorm1d(hidden * heads)
        self.gat2 = GATConv(hidden*heads, hidden, heads=heads, dropout=dropout)
        self.bn2   = nn.BatchNorm1d(hidden * heads)
        self.gat3 = GATConv(hidden*heads, hidden, heads=heads,
                            concat=False, dropout=dropout)
        self.bn3   = nn.BatchNorm1d(hidden)

        pool_dim = hidden * 2 + 10   # mean + max + pairwise
        self.classifier = nn.Sequential(
            nn.Linear(pool_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256),     nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),     nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, edge_index, batch_idx, pw):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.elu(self.bn1(self.gat1(h, edge_index)))
        res = h
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.bn2(self.gat2(h, edge_index)) + res)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.bn3(self.gat3(h, edge_index)))
        h_mean = global_mean_pool(h, batch_idx)
        h_max  = global_max_pool(h, batch_idx)
        h_cat  = torch.cat([h_mean, h_max, pw], dim=1)
        return self.classifier(h_cat)


class ImprovedMLP(nn.Module):
    def __init__(self, num_classes=24, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(220, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, edge_index, batch_idx, pw):
        # x: [21, 10], pw: [1, 10]
        node_f = x.reshape(-1)           # [210]
        feat   = torch.cat([node_f, pw.squeeze(0)])  # [220]
        return self.net(feat.unsqueeze(0))            # [1, 24]


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING (đồng bộ với train_v2.py)
# ══════════════════════════════════════════════════════════════════════════════

FINGERTIPS = [4, 8, 12, 16, 20]

# Dense angle triples (thêm 5 base joints so với code cũ)
ANGLE_TRIPLES = [
    (1,2,3),(2,3,4),
    (5,6,7),(6,7,8),
    (9,10,11),(10,11,12),
    (13,14,15),(14,15,16),
    (17,18,19),(18,19,20),
    # base joints — MỚI
    (0,1,2),(0,5,6),(0,9,10),(0,13,14),(0,17,18),
]

def _angle_between(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1,v2)/(n1*n2), -1, 1))))

def compute_angles_dense(pts):
    asum = np.zeros(21, dtype=np.float32)
    acnt = np.zeros(21, dtype=np.float32)
    for p, c, n in ANGLE_TRIPLES:
        a = _angle_between(pts[p]-pts[c], pts[n]-pts[c]) / 180.0
        asum[c] += a; acnt[c] += 1
    return asum / np.where(acnt > 0, acnt, 1)

def compute_curl_dense(pts):
    wrist  = pts[0]
    curl   = np.zeros(21, dtype=np.float32)
    tip_map = {
        1:4,2:4,3:4,4:4,
        5:8,6:8,7:8,8:8,
        9:12,10:12,11:12,12:12,
        13:16,14:16,15:16,16:16,
        17:20,18:20,19:20,20:20,
    }
    d_wrist = {i: np.linalg.norm(pts[i]-wrist) for i in range(21)}
    for joint, tip in tip_map.items():
        d_j = d_wrist[joint]
        d_t = d_wrist[tip]
        curl[joint] = float(np.clip(d_t/(d_j+1e-6), 0, 2) / 2.0)
    return curl

def compute_tip_dists(pts):
    hand_len = np.linalg.norm(pts[9]-pts[0]) + 1e-6
    dists = np.zeros((21, 5), dtype=np.float32)
    tips  = pts[FINGERTIPS]
    for i in range(21):
        for j, t in enumerate(tips):
            dists[i,j] = np.linalg.norm(pts[i]-t) / hand_len
    return dists

def compute_pw_fingertips(pts):
    hand_len = np.linalg.norm(pts[9]-pts[0]) + 1e-6
    tips = [pts[i] for i in FINGERTIPS]
    dists = []
    for i in range(5):
        for j in range(i+1, 5):
            dists.append(np.linalg.norm(tips[i]-tips[j]) / hand_len)
    return np.array(dists, dtype=np.float32)  # [10]

def normalize_points(pts):
    pts = pts - pts[0]
    scale = np.linalg.norm(pts[9]) + 1e-6
    return pts / scale

def build_node_features(landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts = normalize_points(pts)

    angles = compute_angles_dense(pts)   # [21] dense
    curls  = compute_curl_dense(pts)     # [21] dense
    dists  = compute_tip_dists(pts)      # [21, 5]
    pw     = compute_pw_fingertips(pts)  # [10] — MỚI

    node_x = np.concatenate([
        pts,
        angles.reshape(-1,1),
        curls.reshape(-1,1),
        dists,
    ], axis=1)  # [21, 10]

    return (
        torch.tensor(node_x, dtype=torch.float32),
        torch.tensor(pw, dtype=torch.float32),
    )


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

def draw_ui(frame, pred_label, confidence, fps, hand_detected):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (w,80), (20,20,20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10,25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1, cv2.LINE_AA)
    cv2.putText(frame, "Q: Quit", (w-90,25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1, cv2.LINE_AA)

    if hand_detected:
        color = (80,220,80) if confidence>=0.8 else (80,200,220) if confidence>=0.5 else (80,80,220)
        cv2.putText(frame, pred_label, (w//2-30,65),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, color, 4, cv2.LINE_AA)
        bx, by, bw, bh = 10, h-30, w-20, 14
        cv2.rectangle(frame, (bx,by), (bx+bw,by+bh), (60,60,60), -1)
        cv2.rectangle(frame, (bx,by), (bx+int(bw*confidence),by+bh), color, -1)
        cv2.putText(frame, f"{confidence*100:.1f}%", (bx+bw+5,by+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.putText(frame, "Confidence", (bx,by-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "No hand detected", (w//2-120,55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100,100,100), 2, cv2.LINE_AA)
    return frame


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE LOOP
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(args):
    data_dir = Path(args.data_dir)
    device   = (
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("cpu")
    )
    print(f"Device: {device} | Model type: {args.model_type}")

    with open(data_dir/"meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}
    num_classes  = meta["num_classes"]

    # Load đúng model tương ứng
    if args.model_type == "mlp":
        model = ImprovedMLP(num_classes=num_classes, dropout=0.4)
    else:
        model = GlobalFeatGAT(in_channels=10, num_classes=num_classes,
                              hidden=128, heads=8, dropout=0.3)

    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    print(f"Model loaded: {args.model}")
    print(f"Classes: {list(idx_to_class.values())}")

    # MediaPipe
    mp_hands   = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands_mdl  = mp_hands.Hands(
        static_image_mode        = False,
        max_num_hands            = 1,
        min_detection_confidence = 0.6,
        min_tracking_confidence  = 0.5,
    )

    SMOOTH_N     = 5
    pred_history = deque(maxlen=SMOOTH_N)

    # Chọn camera
    cam_idx = args.camera
    if cam_idx < 0:
        available = []
        for i in range(4):
            c = cv2.VideoCapture(i)
            if c.isOpened():
                available.append(i)
                c.release()
        if not available:
            print("[ERROR] Không tìm thấy camera."); return
        if len(available) == 1:
            cam_idx = available[0]
        else:
            print(f"Tìm thấy cameras: {available}")
            for i in available: print(f"  [{i}] Camera {i}")
            while True:
                ch = input(f"Chọn (mặc định {available[0]}): ").strip()
                if ch == "": cam_idx = available[0]; break
                if ch.isdigit() and int(ch) in available: cam_idx = int(ch); break

    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được camera {cam_idx}"); return

    print(f"\nWebcam {cam_idx} đang chạy — nhấn Q để thoát\n")

    prev_time    = time.time()
    pred_label   = "—"
    confidence   = 0.0
    hand_detected = False

    # Precompute edge_index + batch trên device
    edge_index_dev = EDGE_INDEX.to(device)
    batch_dev      = torch.zeros(21, dtype=torch.long, device=device)

    while True:
        ret, frame = cap.read()
        if not ret: break

        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-6)
        prev_time = now

        frame   = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result  = hands_mdl.process(img_rgb)

        if result.multi_hand_landmarks:
            hand_detected = True
            hand_lm = result.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,200,255), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255,255,255), thickness=1),
            )

            # Feature extraction — dense (đồng bộ train_v2)
            node_x, pw = build_node_features(hand_lm.landmark)
            node_x = node_x.to(device)
            pw_dev = pw.unsqueeze(0).to(device)  # [1, 10]

            with torch.no_grad():
                logits = model(node_x, edge_index_dev, batch_dev, pw_dev)
                probs  = F.softmax(logits, dim=1)[0]
                conf, pred_idx = probs.max(dim=0)

            pred_history.append((pred_idx.item(), conf.item()))

            label_counts = Counter(p[0] for p in pred_history)
            best_label   = label_counts.most_common(1)[0][0]
            avg_conf     = sum(p[1] for p in pred_history if p[0]==best_label) / label_counts[best_label]

            pred_label = idx_to_class.get(best_label, str(best_label))
            confidence = avg_conf
        else:
            hand_detected = False
            pred_history.clear()

        frame = draw_ui(frame, pred_label, confidence, fps, hand_detected)
        cv2.imshow("ASL Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    hands_mdl.close()
    cv2.destroyAllWindows()
    print("Đã thoát.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   type=str, default="./dataset_hand")
    parser.add_argument("--model_type", type=str, default="gat", choices=["gat","mlp"])
    parser.add_argument("--model",      type=str, default="./model/best_model_v2_gat.pt")
    parser.add_argument("--camera",     type=int, default=-1)
    args = parser.parse_args()
    run_inference(args)
