import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, accuracy_score,
)

# ── import lại đúng kiến trúc/feature engineering từ train_v2.py ──────────────
# (đặt train_v2.py cùng thư mục với file này)
from train_v2 import (
    rebuild_node_features, GlobalFeatGAT, ImprovedMLP, compute_pw_fingertips_batch,
)


# ══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL & DATA
# ══════════════════════════════════════════════════════════════════════════════

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(model_name, ckpt_path, num_classes, device):
    if model_name == "mlp":
        model = ImprovedMLP(num_classes=num_classes, dropout=0.4)
    else:
        model = GlobalFeatGAT(in_channels=10, num_classes=num_classes,
                               hidden=128, heads=8, dropout=0.3)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def load_split(data_dir, split):
    raw = torch.load(str(data_dir / f"{split}.pt"), weights_only=False)
    return rebuild_node_features(raw)


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_predictions(model, loader, device):
    all_true, all_pred, all_prob = [], [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)
        prob = torch.softmax(out, dim=1)
        pred = out.argmax(1)
        y = batch.y.view(-1)

        all_true.append(y.cpu().numpy())
        all_pred.append(pred.cpu().numpy())
        all_prob.append(prob.cpu().numpy())

    return (np.concatenate(all_true), np.concatenate(all_pred),
            np.concatenate(all_prob, axis=0))


def compute_full_metrics(y_true, y_pred, num_classes, idx_to_class, out_dir):
    labels_order = list(range(num_classes))
    class_names = [idx_to_class.get(i, str(i)) for i in labels_order]

    overall_acc = accuracy_score(y_true, y_pred)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average="macro", zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average="weighted", zero_division=0)

    prec_pc, rec_pc, f1_pc, sup_pc = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)

    # ── In ra console ──
    print("\n" + "═" * 78)
    print("TỔNG QUAN")
    print("═" * 78)
    print(f"  Overall Accuracy   : {overall_acc:.4f}")
    print(f"  Macro  Precision   : {prec_macro:.4f}")
    print(f"  Macro  Recall      : {rec_macro:.4f}")
    print(f"  Macro  F1          : {f1_macro:.4f}")
    print(f"  Weighted Precision : {prec_w:.4f}")
    print(f"  Weighted Recall    : {rec_w:.4f}")
    print(f"  Weighted F1        : {f1_w:.4f}")

    print("\n" + "═" * 78)
    print(f"{'Class':>6} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'Support':>7}")
    print("─" * 78)
    rows = []
    for i, cls in enumerate(class_names):
        flag = " ⚠" if f1_pc[i] < 0.7 else ""
        print(f"{cls:>6} | {per_class_acc[i]:>6.3f} | {prec_pc[i]:>6.3f} | "
              f"{rec_pc[i]:>6.3f} | {f1_pc[i]:>6.3f} | {sup_pc[i]:>7d}{flag}")
        rows.append({
            "class": cls, "accuracy": per_class_acc[i], "precision": prec_pc[i],
            "recall": rec_pc[i], "f1": f1_pc[i], "support": int(sup_pc[i]),
        })
    print("═" * 78)

    # ── Lưu classification_report dạng text (chuẩn sklearn) ──
    report_txt = classification_report(
        y_true, y_pred, labels=labels_order, target_names=class_names,
        digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    # ── Lưu per-class CSV ──
    import csv
    with open(out_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "accuracy", "precision", "recall", "f1", "support"])
        w.writeheader()
        w.writerows(rows)

    # ── Lưu confusion matrix CSV ──
    with open(out_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + class_names)
        for i, cls in enumerate(class_names):
            w.writerow([cls] + cm[i].tolist())

    # ── Lưu confusion matrix PNG ──
    plot_confusion_matrix(cm, class_names, out_dir / "confusion_matrix.png")

    # ── Lưu summary JSON ──
    summary = {
        "overall_accuracy": float(overall_acc),
        "macro_precision": float(prec_macro), "macro_recall": float(rec_macro), "macro_f1": float(f1_macro),
        "weighted_precision": float(prec_w), "weighted_recall": float(rec_w), "weighted_f1": float(f1_w),
        "num_samples": int(len(y_true)),
        "worst_classes": sorted(rows, key=lambda r: r["f1"])[:5],
    }
    with open(out_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def plot_confusion_matrix(cm, class_names, save_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    fig_size = max(8, n * 0.45)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    thresh = cm.max() / 2 if cm.max() > 0 else 1
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=6, color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# LATENCY / FPS BENCHMARK (quan trọng cho hệ thống real-time)
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def benchmark_latency(model, sample_data, device, n_warmup=20, n_runs=200):
    loader = DataLoader([sample_data], batch_size=1, shuffle=False)
    batch = next(iter(loader)).to(device)

    is_cuda = device.type == "cuda"
    is_mps = device.type == "mps"

    # warmup
    for _ in range(n_warmup):
        _ = model(batch.x, batch.edge_index, batch.batch)
        if is_cuda: torch.cuda.synchronize()
        if is_mps: torch.mps.synchronize()

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(batch.x, batch.edge_index, batch.batch)
        if is_cuda: torch.cuda.synchronize()
        if is_mps: torch.mps.synchronize()
        times.append((time.perf_counter() - t0) * 1000)  # ms

    times = np.array(times)
    return {
        "device": str(device),
        "batch_size": 1,
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std()),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "fps": float(1000.0 / times.mean()),
    }


def get_model_size(model, ckpt_path):
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = Path(ckpt_path).stat().st_size / (1024 * 1024)
    return {
        "total_params": int(n_params),
        "trainable_params": int(n_trainable),
        "checkpoint_size_mb": round(size_mb, 3),
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(args):
    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Device: {device} | Model: {args.model} | Split: {args.split}")

    with open(data_dir / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    num_classes = meta["num_classes"]
    idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}

    print(f"Loading & rebuilding dense features cho split='{args.split}'...")
    data_list = load_split(data_dir, args.split)
    print(f"{args.split}: {len(data_list)} samples")

    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = load_model(args.model, ckpt_path, num_classes, device)

    # ── Model size ──
    size_info = get_model_size(model, ckpt_path)
    print("\n" + "═" * 78)
    print("MODEL INFO")
    print("═" * 78)
    print(f"  Total params       : {size_info['total_params']:,}")
    print(f"  Trainable params   : {size_info['trainable_params']:,}")
    print(f"  Checkpoint size    : {size_info['checkpoint_size_mb']} MB")

    # ── Accuracy / Precision / Recall / F1 / Confusion matrix ──
    y_true, y_pred, y_prob = collect_predictions(model, loader, device)
    summary = compute_full_metrics(y_true, y_pred, num_classes, idx_to_class, out_dir)

    # ── Latency / FPS benchmark (batch_size=1, mô phỏng real-time) ──
    print("\n" + "═" * 78)
    print(f"LATENCY BENCHMARK (batch_size=1, {args.bench_runs} runs trên {device})")
    print("═" * 78)
    bench = benchmark_latency(model, data_list[0], device, n_runs=args.bench_runs)
    print(f"  Mean latency : {bench['mean_ms']:.3f} ms  (± {bench['std_ms']:.3f})")
    print(f"  P50 / P95 / P99 : {bench['p50_ms']:.3f} / {bench['p95_ms']:.3f} / {bench['p99_ms']:.3f} ms")
    print(f"  Throughput   : {bench['fps']:.1f} FPS")
    if bench["fps"] < 15:
        print("  ⚠ FPS < 15 — có thể không đủ mượt cho real-time trên thiết bị này.")
    else:
        print("  ✅ Đủ nhanh cho real-time (≥15 FPS).")

    # ── Lưu toàn bộ kết quả benchmark + model info ──
    full_report = {
        "model": args.model,
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "num_samples": len(data_list),
        "model_info": size_info,
        "metrics_summary": summary,
        "latency_benchmark": bench,
    }
    with open(out_dir / "full_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Đã lưu kết quả vào: {out_dir}/")
    print(f"   - classification_report.txt")
    print(f"   - per_class_metrics.csv")
    print(f"   - confusion_matrix.csv / .png")
    print(f"   - summary_metrics.json")
    print(f"   - full_report.json (tổng hợp tất cả)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./dataset_hand",
                         help="Thư mục chứa meta.json, train/val/test.pt")
    parser.add_argument("--ckpt", type=str, default="./model/best_model_v2_gat.pt",
                         help="Đường dẫn checkpoint .pt")
    parser.add_argument("--model", type=str, default="gat", choices=["gat", "mlp"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--bench_runs", type=int, default=200,
                         help="Số lần lặp đo latency (batch_size=1)")
    parser.add_argument("--out_dir", type=str, default="./eval_results",
                         help="Thư mục lưu kết quả đánh giá")
    args = parser.parse_args()
    main(args)
