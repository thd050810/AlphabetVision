import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
HAND_SOLVER = mp_hands.Hands(
    static_image_mode        = True,
    max_num_hands            = 1,
    min_detection_confidence = 0.3,
)

# ── Graph edges (MediaPipe topology, undirected) ──────────────────────────────
HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def build_edge_index() -> torch.Tensor:
    src, dst = [], []
    for i, j in HAND_EDGES:
        src += [i, j]
        dst += [j, i]
    return torch.tensor([src, dst], dtype=torch.long)

EDGE_INDEX = build_edge_index()

# ── MediaPipe joint index reference ──────────────────────────────────────────
# Wrist : 0
# Thumb : 1(CMC) 2(MCP) 3(IP)  4(TIP)
# Index : 5(MCP) 6(PIP) 7(DIP) 8(TIP)
# Middle: 9(MCP) 10(PIP) 11(DIP) 12(TIP)
# Ring  : 13(MCP) 14(PIP) 15(DIP) 16(TIP)
# Pinky : 17(MCP) 18(PIP) 19(DIP) 20(TIP)

FINGERTIPS = [4, 8, 12, 16, 20]

# Bộ 3 joint để tính góc tại joint giữa: (prev, curr, next)
ANGLE_TRIPLES = [
    (1,2,3),(2,3,4),
    (5,6,7),(6,7,8),
    (9,10,11),(10,11,12),
    (13,14,15),(14,15,16),
    (17,18,19),(18,19,20),
]


# ── Feature engineering ───────────────────────────────────────────────────────

def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def compute_angles(pts: np.ndarray) -> np.ndarray:
    angles = np.zeros(21, dtype=np.float32)
    for prev, curr, nxt in ANGLE_TRIPLES:
        v1 = pts[prev] - pts[curr]
        v2 = pts[nxt]  - pts[curr]
        angles[curr] = angle_between(v1, v2) / 180.0
    return angles


def compute_curl(pts: np.ndarray) -> np.ndarray:
    curl  = np.zeros(21, dtype=np.float32)
    wrist = pts[0]
    finger_groups = [
        (4,  1),   # thumb:  tip=4,  MCP=1
        (8,  5),   # index:  tip=8,  MCP=5
        (12, 9),   # middle: tip=12, MCP=9
        (16, 13),  # ring:   tip=16, MCP=13
        (20, 17),  # pinky:  tip=20, MCP=17
    ]
    for tip_idx, mcp_idx in finger_groups:
        d_tip = np.linalg.norm(pts[tip_idx] - wrist)
        d_mcp = np.linalg.norm(pts[mcp_idx] - wrist)
        curl[mcp_idx] = float(np.clip(d_tip / (d_mcp + 1e-6), 0.0, 1.0))
    return curl


def compute_tip_distances(pts: np.ndarray) -> np.ndarray:
    hand_len = np.linalg.norm(pts[9] - pts[0]) + 1e-6
    tips  = pts[FINGERTIPS]  # [5, 3]
    dists = np.zeros((21, 5), dtype=np.float32)
    for i in range(21):
        for j, tip in enumerate(tips):
            dists[i, j] = np.linalg.norm(pts[i] - tip) / hand_len
    return dists


def build_node_features(landmarks) -> np.ndarray:
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks],
        dtype=np.float32
    )  # [21, 3]

    angles = compute_angles(pts)        # [21]
    curls  = compute_curl(pts)          # [21]
    dists  = compute_tip_distances(pts) # [21, 5]

    features = np.concatenate([
        pts,                    # [21, 3]
        angles.reshape(-1, 1),  # [21, 1]
        curls.reshape(-1, 1),   # [21, 1]
        dists,                  # [21, 5]
    ], axis=1)                  # → [21, 10]

    return features


# ── Extract 1 ảnh ─────────────────────────────────────────────────────────────
def extract_one(img_path: Path, label: int) -> Data | None:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result  = HAND_SOLVER.process(img_rgb)

    if not result.multi_hand_landmarks:
        return None

    hand     = result.multi_hand_landmarks[0]
    features = build_node_features(hand.landmark)  # [21, 10]

    return Data(
        x          = torch.tensor(features, dtype=torch.float),
        edge_index = EDGE_INDEX.clone(),
        y          = torch.tensor([label], dtype=torch.long),
    )


# ── Extract 1 split ───────────────────────────────────────────────────────────
def extract_split(split_dir: Path, class_to_idx: dict) -> tuple[list, dict]:
    data_list = []
    stats     = {"total": 0, "success": 0, "failed": 0, "per_class": {}}
    classes   = sorted([d for d in split_dir.iterdir() if d.is_dir()])

    for cls_dir in tqdm(classes, desc=f"  {split_dir.name}", leave=False):
        cls_name = cls_dir.name
        if cls_name not in class_to_idx:
            continue

        label  = class_to_idx[cls_name]
        images = sorted([
            f for f in cls_dir.iterdir()
            if f.suffix.lower() in IMAGE_EXTS
        ])

        ok = fail = 0
        for img_path in images:
            stats["total"] += 1
            data = extract_one(img_path, label)
            if data is not None:
                data_list.append(data)
                ok += 1
                stats["success"] += 1
            else:
                fail += 1
                stats["failed"] += 1

        stats["per_class"][cls_name] = {"ok": ok, "fail": fail}

    return data_list, stats


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args):
    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    splits = ["train", "val", "test"]
    for sp in splits:
        if not (src / sp).exists():
            raise FileNotFoundError(f"Không tìm thấy: {src / sp}")

    # Class mapping từ train split
    train_classes = sorted([d.name for d in (src / "train").iterdir() if d.is_dir()])
    class_to_idx  = {cls: i for i, cls in enumerate(train_classes)}
    idx_to_class  = {i: cls for cls, i in class_to_idx.items()}

    print(f"Classes ({len(train_classes)}): {train_classes}")
    print(f"Node feature dims: 21 × 10 = 210\n")

    all_stats = {}

    for sp in splits:
        print(f"[{sp}] Đang extract...")
        data_list, stats = extract_split(src / sp, class_to_idx)

        out_path = dst / f"{sp}.pt"
        torch.save(data_list, str(out_path))
        all_stats[sp] = stats

        pct = stats["success"] / stats["total"] * 100 if stats["total"] else 0
        print(f"  → {stats['success']}/{stats['total']} ảnh ({pct:.1f}%) — {out_path}\n")

    # meta.json
    meta = {
        "num_classes"   : len(train_classes),
        "class_to_idx"  : class_to_idx,
        "idx_to_class"  : {str(k): v for k, v in idx_to_class.items()},
        "node_features" : 10,
        "feature_names" : [
            "x", "y", "z",
            "angle", "curl",
            "d_thumb", "d_index", "d_middle", "d_ring", "d_pinky"
        ],
        "num_nodes"     : 21,
        "stats"         : all_stats,
    }
    with open(dst / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"meta.json → {dst / 'meta.json'}")
    print("\nTóm tắt:")
    for sp in splits:
        s = all_stats[sp]
        print(f"  {sp:5s}: {s['success']:>5} graphs | {s['failed']:>4} bị bỏ qua")

    for sp in splits:
        s   = all_stats[sp]
        pct = s["failed"] / s["total"] * 100 if s["total"] else 0
        if pct > 10:
            print(
                f"\n[WARN] {sp}: {pct:.1f}% ảnh không detect được tay — "
                f"thử giảm min_detection_confidence."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks + feature engineering")
    parser.add_argument("--src", type=str, default="./dataset_split")
    parser.add_argument("--dst", type=str, default="./dataset_hand")
    args = parser.parse_args()
    main(args)
