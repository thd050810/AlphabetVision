import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_class(image_paths: list[Path], train_r: float, val_r: float, seed: int):
    rng = random.Random(seed)
    paths = image_paths[:]
    rng.shuffle(paths)

    n       = len(paths)
    n_train = int(n * train_r)
    n_val   = int(n * val_r)

    train = paths[:n_train]
    val   = paths[n_train : n_train + n_val]
    test  = paths[n_train + n_val :]

    return train, val, test


def copy_files(files: list[Path], dst_class_dir: Path):
    dst_class_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dst_class_dir / f.name)


def main(args):
    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {src}")

    # Lấy danh sách class (mỗi subfolder = 1 class)
    classes = sorted([d for d in src.iterdir() if d.is_dir()])
    if not classes:
        raise ValueError(f"Không có subfolder nào trong {src}")

    print(f"Tìm thấy {len(classes)} class: {[c.name for c in classes]}")
    print(f"Tỉ lệ split: train={args.train_ratio} / val={args.val_ratio} / test={1 - args.train_ratio - args.val_ratio:.2f}")
    print(f"Output: {dst}\n")

    total_train = total_val = total_test = 0

    for cls_dir in classes:
        images = sorted([
            f for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        ])

        if not images:
            print(f"  [{cls_dir.name}] Bỏ qua — không có ảnh")
            continue

        train_files, val_files, test_files = split_class(
            images, args.train_ratio, args.val_ratio, args.seed
        )

        copy_files(train_files, dst / "train" / cls_dir.name)
        copy_files(val_files,   dst / "val"   / cls_dir.name)
        copy_files(test_files,  dst / "test"  / cls_dir.name)

        total_train += len(train_files)
        total_val   += len(val_files)
        total_test  += len(test_files)

        print(
            f"  [{cls_dir.name}] "
            f"total={len(images)} → "
            f"train={len(train_files)} | val={len(val_files)} | test={len(test_files)}"
        )

    total = total_train + total_val + total_test
    print(f"\nTổng cộng: {total} ảnh")
    print(f"  train : {total_train} ({total_train/total*100:.1f}%)")
    print(f"  val   : {total_val}   ({total_val/total*100:.1f}%)")
    print(f"  test  : {total_test}  ({total_test/total*100:.1f}%)")
    print(f"\nDone! Dataset đã lưu tại: {dst.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stratified train/val/test split cho image dataset")
    parser.add_argument("--src",         type=str,   default="./dataset",       help="Thư mục dataset gốc")
    parser.add_argument("--dst",         type=str,   default="./dataset_split", help="Thư mục output")
    parser.add_argument("--train_ratio", type=float, default=0.70,              help="Tỉ lệ train (default 0.70)")
    parser.add_argument("--val_ratio",   type=float, default=0.15,              help="Tỉ lệ val   (default 0.15)")
    parser.add_argument("--seed",        type=int,   default=42,                help="Random seed")
    args = parser.parse_args()

    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio phải < 1.0")

    main(args)
