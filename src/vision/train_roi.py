"""ROI 消融：用 XML 最大框裁剪缺陷区域再分类，与整图基线做控制变量对比。

设计（面试要点）：
- 唯一变量是输入区域：整图 vs 最大缺陷框 ROI。
- 样本数、8:1:1 划分、seed、轮数、lr、增强、模型全部与 train.py 一致，保证公平对比。
- 每图多框时只取面积最大的框（若全裁会让样本膨胀到 4189，失去可比性）。
- 裁剪框外扩 15% 保留上下文，避免切太紧丢缺陷边缘。

输出：
- models/resnet18_roi.pt
- results/train_roi.json
- results/cm_roi.png
- results/ablation_roi.json（整图 vs ROI 每类 F1 对比 + 提升）

用法：python src/vision/train_roi.py --epochs 10 --batch-size 32
"""

from __future__ import annotations

import argparse
import copy
import json
import xml.etree.ElementTree as ET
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

from train import CLASS_NAMES, CLASS_TO_IDX, SEED, make_transforms, plot_cm, predict, set_seed


class NEUROIDataset(Dataset):
    """按 XML 最大框裁 ROI；读不到框/框异常时回退整图，并在报告里计数。"""

    def __init__(self, csv_path: Path, project_root: Path, train: bool, stat: dict):
        self.df = pd.read_csv(csv_path)
        self.root = project_root
        self.tf = make_transforms(train)
        self.stat = stat

    def __len__(self):
        return len(self.df)

    def _largest_box(self, xml_path: Path, w: int, h: int):
        tree = ET.parse(xml_path)
        boxes = []
        for obj in tree.findall(".//object"):
            b = obj.find("bndbox")
            if b is None:
                continue
            try:
                x1 = max(0, int(float(b.findtext("xmin"))))
                y1 = max(0, int(float(b.findtext("ymin"))))
                x2 = min(w, int(float(b.findtext("xmax"))))
                y2 = min(h, int(float(b.findtext("ymax"))))
            except (TypeError, ValueError):
                continue
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
        if not boxes:
            return None
        # 取面积最大的框
        return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img_path = self.root / Path(str(row["image_rel"]))
        xml_path = self.root / Path(str(row["xml_rel"]))
        img = Image.open(img_path).convert("RGB")
        box = None
        if xml_path.exists():
            box = self._largest_box(xml_path, img.width, img.height)
        if box is None:
            self.stat["fallback_full_image"] += 1
            crop = img
        else:
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            pad_x, pad_y = int(bw * 0.15), int(bh * 0.15)
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(img.width, x2 + pad_x), min(img.height, y2 + pad_y)
            crop = img.crop((x1, y1, x2, y2))
        label = CLASS_TO_IDX[str(row["class"])]
        return self.tf(crop), label


def build_model(device):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model.to(device)


def main():
    ap = argparse.ArgumentParser(description="ResNet18 ROI 消融（XML 最大框裁剪）")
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

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else args.device if args.device != "auto" else "cpu"
    )
    use_amp = device.type == "cuda"
    set_seed(args.seed)

    stat = {"fallback_full_image": 0}
    train_ds = NEUROIDataset(processed / "train.csv", project_root, True, stat)
    val_ds = NEUROIDataset(processed / "val.csv", project_root, False, stat)
    test_ds = NEUROIDataset(processed / "test.csv", project_root, False, stat)
    loaders = {
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0),
        "val": DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0),
    }

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"device={device} amp={use_amp} 划分=与整图基线完全相同 (seed={args.seed})")
    print(f"ROI 策略: 每图取最大缺陷框 + 15% 上下文外扩\n")

    best_f1, best_state, best_epoch = -1.0, None, -1
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in loaders["train"]:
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
        p, yt = predict(model, loaders["val"], device, use_amp)
        val_f1 = f1_score(yt, p, average="macro")
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, ep
            best_state = copy.deepcopy(model.state_dict())
        print(f"ep {ep:02d}/{args.epochs}  loss={loss_sum/n:.4f}  val_macro_f1={val_f1:.4f}"
              + ("  <- best" if best_epoch == ep else ""))

    model.load_state_dict(best_state)
    p, yt = predict(model, loaders["test"], device, use_amp)
    test_acc = accuracy_score(yt, p)
    test_f1_macro = f1_score(yt, p, average="macro")
    per_class_f1 = f1_score(yt, p, labels=range(len(CLASS_NAMES)), average=None)
    cm = confusion_matrix(yt, p, labels=range(len(CLASS_NAMES)))
    cm_path = results_dir / "cm_roi.png"
    plot_cm(cm, "ResNet18 ROI (largest bbox) confusion matrix", cm_path)

    ckpt = models_dir / "resnet18_roi.pt"
    torch.save({"model_state_dict": best_state, "class_names": CLASS_NAMES,
                "best_epoch": best_epoch, "val_macro_f1": round(best_f1, 4),
                "args": vars(args)}, ckpt)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "resnet18_imagenet1k_v1_fc6_roi_largest_box",
        "roi_strategy": "largest bbox per image + 15% context padding, resize 224",
        "device": str(device), "args": vars(args),
        "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1_macro, 4),
        "per_class_f1": {c: round(float(f), 4) for c, f in zip(CLASS_NAMES, per_class_f1)},
        "confusion_matrix": cm.tolist(),
        "fallback_full_image_count": stat["fallback_full_image"],
    }
    (results_dir / "train_roi.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 与整图基线出对比
    full_path = results_dir / "train_full.json"
    ablation = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                "control_variables": "样本数/划分/seed/轮数/lr/增强/模型 全一致，唯一变量=输入区域",
                "roi_strategy": report["roi_strategy"]}
    if full_path.exists():
        full = json.loads(full_path.read_text(encoding="utf-8"))
        ablation["full_image"] = {
            "test_accuracy": full["test_accuracy"], "test_macro_f1": full["test_macro_f1"],
            "per_class_f1": full["per_class_f1"]}
        ablation["roi"] = {
            "test_accuracy": report["test_accuracy"], "test_macro_f1": report["test_macro_f1"],
            "per_class_f1": report["per_class_f1"]}
        ablation["delta_macro_f1"] = round(report["test_macro_f1"] - full["test_macro_f1"], 4)
        ablation["delta_accuracy"] = round(report["test_accuracy"] - full["test_accuracy"], 4)
        ablation["per_class_delta_f1"] = {
            c: round(report["per_class_f1"][c] - full["per_class_f1"][c], 4) for c in CLASS_NAMES}
    (results_dir / "ablation_roi.json").write_text(
        json.dumps(ablation, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== ROI test: acc={test_acc:.4f} macro_f1={test_f1_macro:.4f} best_ep={best_epoch} ===")
    for c, f in zip(CLASS_NAMES, per_class_f1):
        print(f"  {c:<18} {f:.4f}")
    if "delta_macro_f1" in ablation:
        print(f"\n=== 消融对比 (ROI - 整图) ===")
        print(f"  macro-F1: {ablation['delta_macro_f1']:+.4f}  accuracy: {ablation['delta_accuracy']:+.4f}")
        for c, d in ablation["per_class_delta_f1"].items():
            print(f"  {c:<18} {d:+.4f}")
    print(f"回退整图次数={stat['fallback_full_image']} | 对比报告 results/ablation_roi.json")


if __name__ == "__main__":
    main()
