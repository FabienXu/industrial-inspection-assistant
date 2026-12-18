"""对照实验：ResNet18 从零训练（不用 ImageNet 预训练），与 train.py 的迁移学习做对比。

控制变量：除"是否加载预训练权重"外，样本/划分/seed/轮数/lr/增强/模型结构全一致。
用于量化迁移学习的增益（简历里"调优前后对比"的硬指标）。

输出：models/resnet18_scratch.pt, results/train_scratch.json, results/cm_scratch.png,
      results/ablation_pretrain.json

用法：python src/vision/train_scratch.py --epochs 10 --batch-size 32
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from train import CLASS_NAMES, NEUDataset, SEED, plot_cm, predict, set_seed


def main():
    ap = argparse.ArgumentParser(description="ResNet18 从零训练对照")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    processed, results_dir, models_dir = root / "data/processed", root / "results", root / "models"
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else args.device if args.device != "auto" else "cpu")
    use_amp = device.type == "cuda"
    set_seed(args.seed)

    tr = DataLoader(NEUDataset(processed / "train.csv", root, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    va = DataLoader(NEUDataset(processed / "val.csv", root, False), batch_size=args.batch_size, shuffle=False, num_workers=0)
    te = DataLoader(NEUDataset(processed / "test.csv", root, False), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = resnet18(weights=None)  # 关键差异：从零初始化
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"[SCRATCH] device={device} amp={use_amp} seed={args.seed} —— 无预训练权重")
    best_f1, best_state, best_ep = -1.0, None, -1
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ls, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext():
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ls += loss.item() * y.size(0); n += y.size(0)
        scheduler.step()
        p, yt = predict(model, va, device, use_amp)
        f1 = f1_score(yt, p, average="macro")
        if f1 > best_f1:
            best_f1, best_state, best_ep = f1, copy.deepcopy(model.state_dict()), ep
        print(f"ep {ep:02d}/{args.epochs} loss={ls/n:.4f} val_macro_f1={f1:.4f}" + ("  <- best" if best_ep == ep else ""))

    model.load_state_dict(best_state)
    p, yt = predict(model, te, device, use_amp)
    acc = accuracy_score(yt, p)
    mf1 = f1_score(yt, p, average="macro")
    pf1 = f1_score(yt, p, labels=range(len(CLASS_NAMES)), average=None)
    cm = confusion_matrix(yt, p, labels=range(len(CLASS_NAMES)))
    cm_path = results_dir / "cm_scratch.png"
    plot_cm(cm, "ResNet18 from scratch confusion matrix", cm_path)
    torch.save({"model_state_dict": best_state, "class_names": CLASS_NAMES,
                "best_epoch": best_ep, "args": vars(args)}, models_dir / "resnet18_scratch.pt")

    rep = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "resnet18_from_scratch_fc6", "device": str(device),
        "best_epoch": best_ep, "test_accuracy": round(acc, 4), "test_macro_f1": round(mf1, 4),
        "per_class_f1": {c: round(float(f), 4) for c, f in zip(CLASS_NAMES, pf1)},
        "confusion_matrix": cm.tolist(), "duration_sec": round(time.time() - t0, 1),
    }
    (results_dir / "train_scratch.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    full_path = results_dir / "train_full.json"
    if full_path.exists():
        full = json.loads(full_path.read_text(encoding="utf-8"))
        abl = {
            "generated_at": rep["generated_at"],
            "control_variables": "样本/划分/seed/轮数/lr/增强/模型结构全一致，唯一变量=是否用 ImageNet 预训练",
            "from_scratch": {"test_accuracy": rep["test_accuracy"], "test_macro_f1": rep["test_macro_f1"]},
            "pretrained": {"test_accuracy": full["test_accuracy"], "test_macro_f1": full["test_macro_f1"]},
            "delta_accuracy": round(full["test_accuracy"] - acc, 4),
            "delta_macro_f1": round(full["test_macro_f1"] - mf1, 4),
        }
        (results_dir / "ablation_pretrain.json").write_text(
            json.dumps(abl, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== 迁移学习增益 (预训练 - 从零) ===")
        print(f"  accuracy +{abl['delta_accuracy']:.4f} ({acc:.4f} -> {full['test_accuracy']:.4f})")
        print(f"  macro-F1 +{abl['delta_macro_f1']:.4f} ({mf1:.4f} -> {full['test_macro_f1']:.4f})")

    print(f"\n=== SCRATCH test acc={acc:.4f} macro_f1={mf1:.4f} best_ep={best_ep} ===")


if __name__ == "__main__":
    main()
