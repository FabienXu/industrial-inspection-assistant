"""ResNet18 整图分类基线（迁移学习）。

- 预训练 resnet18(IMAGENET1K_V1)，fc 改成 6 类；灰度图复制成 3 通道以复用 ImageNet 权重。
- 轻增强：随机水平翻转 + 小角度旋转；输入 resize 224。
- AdamW + cosine 调度 + 混合精度（GPU 上 fp16，省显存）。
- 按 val macro-F1 选最佳权重，训练结束后在 test 出 accuracy / 每类 F1 / 混淆矩阵。

输出：
- models/resnet18_full.pt
- results/train_full.json（history + test 指标）
- results/cm_full.png（混淆矩阵）

用法：
    python src/vision/train.py --epochs 10 --batch-size 32
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_transforms(train: bool):
    common = [transforms.Resize((224, 224))]
    if train:
        common += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
        ]
    common += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(common)


class NEUDataset(Dataset):
    def __init__(self, csv_path: Path, project_root: Path, train: bool):
        self.df = pd.read_csv(csv_path)
        self.root = project_root
        self.tf = make_transforms(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img_path = self.root / Path(str(row["image_rel"]))
        img = Image.open(img_path).convert("RGB")  # 灰度复制成 3 通道，复用 ImageNet 权重
        label = CLASS_TO_IDX[str(row["class"])]
        return self.tf(img), label


def build_model(num_classes: int, device: torch.device):
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    preds, labels = [], []
    ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with ctx:
            logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(labels)


def plot_cm(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="ResNet18 整图分类基线")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    processed = project_root / "data" / "processed"
    results_dir = project_root / "results"
    models_dir = project_root / "models"
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"
    set_seed(args.seed)

    train_ds = NEUDataset(processed / "train.csv", project_root, train=True)
    val_ds = NEUDataset(processed / "val.csv", project_root, train=False)
    test_ds = NEUDataset(processed / "test.csv", project_root, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(len(CLASS_NAMES), device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"device={device}  amp={use_amp}  train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"epochs={args.epochs} bs={args.batch_size} lr={args.lr} seed={args.seed}\n")

    history, best_f1, best_state, best_epoch = [], -1.0, None, -1
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext():
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * y.size(0)
            n += y.size(0)
        scheduler.step()

        p, yt = predict(model, val_loader, device, use_amp)
        val_acc = accuracy_score(yt, p)
        val_f1 = f1_score(yt, p, average="macro")
        history.append({
            "epoch": ep,
            "train_loss": round(loss_sum / n, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "lr": round(scheduler.get_last_lr()[0], 6),
        })
        flag = ""
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, ep
            best_state = copy.deepcopy(model.state_dict())
            flag = "  <- best"
        print(f"ep {ep:02d}/{args.epochs}  loss={loss_sum/n:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}{flag}")

    # 载入最佳权重，在 test 上评估
    model.load_state_dict(best_state)
    p, yt = predict(model, test_loader, device, use_amp)
    test_acc = accuracy_score(yt, p)
    test_f1_macro = f1_score(yt, p, average="macro")
    per_class_f1 = f1_score(yt, p, labels=range(len(CLASS_NAMES)), average=None)
    cm = confusion_matrix(yt, p, labels=range(len(CLASS_NAMES)))

    cm_path = results_dir / "cm_full.png"
    plot_cm(cm, "ResNet18 full-image confusion matrix", cm_path)

    ckpt_path = models_dir / "resnet18_full.pt"
    torch.save({
        "model_state_dict": best_state,
        "class_names": CLASS_NAMES,
        "best_epoch": best_epoch,
        "val_macro_f1": round(best_f1, 4),
        "args": vars(args),
    }, ckpt_path)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "resnet18_imagenet1k_v1_fc6",
        "device": str(device),
        "use_amp": use_amp,
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1_macro, 4),
        "per_class_f1": {c: round(float(f), 4) for c, f in zip(CLASS_NAMES, per_class_f1)},
        "confusion_matrix": cm.tolist(),
        "history": history,
        "duration_sec": round(time.time() - t0, 1),
        "artifacts": {
            "checkpoint": str(ckpt_path.relative_to(project_root).as_posix()),
            "confusion_matrix": str(cm_path.relative_to(project_root).as_posix()),
        },
    }
    out = results_dir / "train_full.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== test: acc={test_acc:.4f} macro_f1={test_f1_macro:.4f} best_epoch={best_epoch} ===")
    for c, f in zip(CLASS_NAMES, per_class_f1):
        print(f"  {c:<18} {f:.4f}")
    print(f"耗时 {report['duration_sec']}s | 指标 {out} | 混淆矩阵 {cm_path}")


if __name__ == "__main__":
    main()
