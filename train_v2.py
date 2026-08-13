import argparse, json, math, random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE RE-ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
FINGERTIPS = [4, 8, 12, 16, 20]

ANGLE_TRIPLES = [
    # original
    (1,2,3),(2,3,4),
    (5,6,7),(6,7,8),
    (9,10,11),(10,11,12),
    (13,14,15),(14,15,16),
    (17,18,19),(18,19,20),
    # thêm: base joints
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
    cnt = np.where(acnt > 0, acnt, 1)
    return asum / cnt  # [21]

def compute_curl_dense(pts):
    wrist = pts[0]
    curl  = np.zeros(21, dtype=np.float32)
    tip_map = {1:4,2:4,3:4,4:4, 5:8,6:8,7:8,8:8,
               9:12,10:12,11:12,12:12, 13:16,14:16,15:16,16:16,
               17:20,18:20,19:20,20:20}
    d_wrist = {i: np.linalg.norm(pts[i]-wrist) for i in range(21)}
    for joint, tip in tip_map.items():
        d_j = d_wrist[joint]
        d_t = d_wrist[tip]
        curl[joint] = float(np.clip(d_t/(d_j+1e-6), 0, 2)/2.0)
    return curl  # [21], fully dense

def compute_tip_dists(pts):
    hand_len = np.linalg.norm(pts[9]-pts[0]) + 1e-6
    dists = np.zeros((21,5), dtype=np.float32)
    tips  = pts[FINGERTIPS]
    for i in range(21):
        for j, t in enumerate(tips):
            dists[i,j] = np.linalg.norm(pts[i]-t) / hand_len
    return dists

def rebuild_node_features(data_list):
    new_list = []
    for d in data_list:
        x   = d.x.numpy()    # [21, 10]
        pts = x[:, :3]       # x_rel, y_rel, z_rel (đã normalized)

        angles = compute_angles_dense(pts)  # [21]
        curls  = compute_curl_dense(pts)    # [21]
        dists  = compute_tip_dists(pts)     # [21, 5]

        new_x = np.concatenate([
            pts,
            angles.reshape(-1,1),
            curls.reshape(-1,1),
            dists,
        ], axis=1)  # [21, 10]

        new_list.append(Data(
            x          = torch.tensor(new_x, dtype=torch.float),
            edge_index = d.edge_index.clone(),
            y          = d.y.clone(),
        ))
    return new_list

def compute_pw_fingertips_batch(batch_x, batch_idx):
    B  = batch_idx.max().item() + 1
    pw = torch.zeros(B, 10, dtype=batch_x.dtype, device=batch_x.device)
    for b in range(B):
        mask = (batch_idx == b)
        pts  = batch_x[mask, :3]          # [21, 3]
        hand_len = (pts[9] - pts[0]).norm() + 1e-6
        tips = pts[FINGERTIPS]            # [5, 3]
        idx  = 0
        for i in range(5):
            for j in range(i+1, 5):
                pw[b, idx] = (tips[i]-tips[j]).norm() / hand_len
                idx += 1
    return pw   # [B, 10]


# ══════════════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════════════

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

    def forward(self, x, edge_index, batch_idx):
        pw  = compute_pw_fingertips_batch(x, batch_idx)  # [B, 10]
        B   = batch_idx.max().item() + 1
        out = []
        for b in range(B):
            mask    = (batch_idx == b)
            node_f  = x[mask].reshape(-1)          # [210]
            feat    = torch.cat([node_f, pw[b]])   # [220]
            out.append(feat)
        return self.net(torch.stack(out))


class GlobalFeatGAT(nn.Module):
    def __init__(self, in_channels=10, num_classes=24,
                 hidden=128, heads=8, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(in_channels,   hidden, heads=heads, dropout=dropout)
        self.bn1   = nn.BatchNorm1d(hidden * heads)
        self.gat2 = GATConv(hidden*heads,  hidden, heads=heads, dropout=dropout)
        self.bn2   = nn.BatchNorm1d(hidden * heads)
        self.gat3 = GATConv(hidden*heads,  hidden, heads=heads, concat=False, dropout=dropout)
        self.bn3   = nn.BatchNorm1d(hidden)

        pool_dim = hidden * 2 + 10   # mean + max + pairwise
        self.classifier = nn.Sequential(
            nn.Linear(pool_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256),     nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),     nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, edge_index, batch_idx):
        pw = compute_pw_fingertips_batch(x, batch_idx)   # [B, 10]

        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.elu(self.bn1(self.gat1(h, edge_index)))

        res = h
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.bn2(self.gat2(h, edge_index)) + res)

        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.bn3(self.gat3(h, edge_index)))

        h_mean = global_mean_pool(h, batch_idx)
        h_max  = global_max_pool(h, batch_idx)
        h_cat  = torch.cat([h_mean, h_max, pw], dim=1)  # [B, hidden*2+10]
        return self.classifier(h_cat)


# ══════════════════════════════════════════════════════════════════════════════
# LOSS & AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5, label_smoothing=0.08, weight=None):
        super().__init__()
        self.gamma = gamma; self.label_smoothing = label_smoothing; self.weight = weight

    def forward(self, logits, labels):
        ce   = F.cross_entropy(logits, labels, weight=self.weight,
                               reduction="none", label_smoothing=self.label_smoothing)
        p    = torch.exp(-ce)
        return (((1-p)**self.gamma) * ce).mean()


def augment_batch(batch, noise_std=0.005, rotate_prob=0.5, scale_prob=0.3):
    x = batch.x.clone()
    noise = torch.randn_like(x) * noise_std
    x = x + noise   # NO clamp!

    B = batch.batch.max().item() + 1
    for b in range(B):
        mask = (batch.batch == b)
        if random.random() < rotate_prob:
            ang = random.uniform(-15, 15) * math.pi / 180
            ca, sa = math.cos(ang), math.sin(ang)
            xy = x[mask, :2].clone()
            x[mask, 0] = ca*xy[:,0] - sa*xy[:,1]
            x[mask, 1] = sa*xy[:,0] + ca*xy[:,1]
        if random.random() < scale_prob:
            s = random.uniform(0.9, 1.1)
            x[mask, :3] = x[mask, :3] * s

    batch.x = x
    return batch


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN / EVAL
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, criterion, device, noise_std=0.005):
    model.train()
    total_loss = correct = total = 0
    for batch in loader:
        batch = augment_batch(batch, noise_std=noise_std)
        batch = batch.to(device)
        optimizer.zero_grad()
        out  = model(batch.x, batch.edge_index, batch.batch)
        y    = batch.y.view(-1)
        loss = criterion(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        correct    += (out.argmax(1) == y).sum().item()
        total      += batch.num_graphs
    return total_loss/total, correct/total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for batch in loader:
        batch = batch.to(device)
        out  = model(batch.x, batch.edge_index, batch.batch)
        y    = batch.y.view(-1)
        loss = criterion(out, y)
        total_loss += loss.item() * batch.num_graphs
        correct    += (out.argmax(1) == y).sum().item()
        total      += batch.num_graphs
    return total_loss/total, correct/total


@torch.no_grad()
def eval_per_class(model, loader, num_classes, idx_to_class, device):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for batch in loader:
        batch = batch.to(device)
        out   = model(batch.x, batch.edge_index, batch.batch)
        preds = out.argmax(1).cpu().numpy()
        lbls  = batch.y.view(-1).cpu().numpy()
        for p, l in zip(preds, lbls):
            cm[l][p] += 1

    print(f"\n{'Cls':>4} | {'Acc':>6} | {'F1':>6} | {'Sup':>5} | Top errors")
    print("-"*65)
    accs, f1s = [], []
    for i in range(num_classes):
        cls = idx_to_class.get(i, str(i))
        tp, fp = cm[i,i], cm[:,i].sum()-cm[i,i]
        fn, sup = cm[i,:].sum()-cm[i,i], cm[i,:].sum()
        acc_i = cm[i,i]/sup if sup>0 else 0
        prec  = tp/(tp+fp) if (tp+fp)>0 else 0
        rec   = tp/(tp+fn) if (tp+fn)>0 else 0
        f1    = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        accs.append(acc_i); f1s.append(f1)
        errs = sorted([(cm[i,j], idx_to_class.get(j,str(j))) for j in range(num_classes) if i!=j and cm[i,j]>0], reverse=True)[:3]
        err_str = "  ".join([f"→{c}:{n}" for n, c in errs])
        flag = " ⚠" if acc_i < 0.7 else ""
        print(f"{cls:>4} | {acc_i:>6.3f} | {f1:>6.3f} | {sup:>5} | {err_str}{flag}")
    print(f"\nMean acc: {np.mean(accs):.4f} | Macro F1: {np.mean(f1s):.4f}")
    return cm


class EarlyStopping:
    def __init__(self, patience=25, min_delta=1e-4):
        self.patience=patience; self.min_delta=min_delta
        self.counter=0; self.best_score=None
    def step(self, val_acc):
        if self.best_score is None or val_acc > self.best_score+self.min_delta:
            self.best_score=val_acc; self.counter=0
        else:
            self.counter+=1
        return self.counter >= self.patience


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(args):
    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    device   = (
        torch.device("mps")  if torch.backends.mps.is_available() else
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("cpu")
    )
    print(f"Device: {device} | Model: {args.model}")

    with open(data_dir/"meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    num_classes  = meta["num_classes"]
    idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}

    # Load & rebuild features
    print("Loading & rebuilding dense features...")
    train_data = rebuild_node_features(torch.load(str(data_dir/"train.pt"), weights_only=False))
    val_data   = rebuild_node_features(torch.load(str(data_dir/"val.pt"),   weights_only=False))
    test_data  = rebuild_node_features(torch.load(str(data_dir/"test.pt"),  weights_only=False))
    print(f"train: {len(train_data)} | val: {len(val_data)} | test: {len(test_data)}")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_data,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_data,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Model
    if args.model == "mlp":
        model = ImprovedMLP(num_classes=num_classes, dropout=0.4)
    else:
        model = GlobalFeatGAT(in_channels=10, num_classes=num_classes,
                              hidden=128, heads=8, dropout=0.3)
    model = model.to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    # Class weights — upweight các class khó
    label_counts = np.zeros(num_classes)
    for d in train_data:
        label_counts[d.y.item()] += 1
    difficult = {4,7,16,17,18,20}   # E,H,R,S,T,V (acc < 20% trong model cũ)
    cw = torch.ones(num_classes)
    for c in difficult:
        cw[c] = 2.0
    cw = (cw / cw.sum() * num_classes).to(device)

    optimizer  = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    criterion  = FocalLoss(gamma=1.5, label_smoothing=0.08, weight=cw)
    warmup     = 10

    def lr_lambda(ep):
        if ep < warmup:
            return (ep+1)/warmup
        prog = (ep-warmup)/max(args.epochs-warmup, 1)
        return 0.5*(1+math.cos(math.pi*prog))

    scheduler  = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    early_stop = EarlyStopping(patience=25)

    best_val_acc = 0.0
    best_ckpt = model_dir / f"best_model_v2_{args.model}.pt"

    print(f"\n── Training ─────────────────────────────────────")
    for epoch in range(1, args.epochs+1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device, args.noise_std)
        va_loss, va_acc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), best_ckpt)

        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"Ep {epoch:>3}/{args.epochs} | Tr {tr_loss:.4f}/{tr_acc:.4f} | "
                  f"Va {va_loss:.4f}/{va_acc:.4f} | Best {best_val_acc:.4f} | LR {lr_now:.2e}")

        if early_stop.step(va_acc):
            print(f"\nEarly stopping tại epoch {epoch}")
            break

    print(f"\n── Test Evaluation ──────────────────────────────")
    model.load_state_dict(torch.load(best_ckpt, weights_only=True))
    te_loss, te_acc = eval_epoch(model, test_loader, criterion, device)
    print(f"Test loss: {te_loss:.4f} | Test acc: {te_acc:.4f}")
    eval_per_class(model, test_loader, num_classes, idx_to_class, device)

    tr_loss_f, tr_acc_f = eval_epoch(model, train_loader, criterion, device)
    gap = tr_acc_f - te_acc
    print(f"\n── Overfitting Analysis ─────────────────────────")
    print(f"  Train: {tr_acc_f:.4f} | Val: {best_val_acc:.4f} | Test: {te_acc:.4f}")
    print(f"  Train-Test gap: {gap:.4f}")
    if   gap > 0.10: print("  ⚠️  Overfitting")
    elif gap < -0.02: print("  ⚠️  Features chưa đủ discriminative")
    else:             print("  ✅ Good generalization")
    print(f"\nModel: {best_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   type=str,   default="./dataset_hand")
    parser.add_argument("--model_dir",  type=str,   default="./model")
    parser.add_argument("--model",      type=str,   default="gat", choices=["gat","mlp"])
    parser.add_argument("--epochs",     type=int,   default=300)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--noise_std",  type=float, default=0.005)
    args = parser.parse_args()
    main(args)
