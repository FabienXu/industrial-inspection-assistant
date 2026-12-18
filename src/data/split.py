"""分层 8:1:1 划分 NEU-DET：train / val / test。

关键约束：
1. 固定随机种子，结果可复现；
2. 按类别分层，每类 300 张按 240/30/30 分配；
3. MD5 相同的重复图（Pa_101 / Pa_105）必须绑在同一子集，防止泄漏。

输出：
- data/processed/split.csv       全量（image_name,class,split,...）
- data/processed/{train,val,test}.csv
- results/split_report.json      每类每子集数量、重复图归属、种子等

用法：
    python src/data/split.py --data-dir "../NEU surface defect database"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# 前缀 -> 类别名（官网 NEU-DET 命名）
PREFIX_TO_CLASS = {
    "cr": "crazing",
    "in": "inclusion",
    "pa": "patches",
    "ps": "pitted_surface",
    "rs": "rolled-in_scale",
    "sc": "scratches",
}
IMG_NAME_RE = re.compile(r"^([a-zA-Z]+)_(\d+)\.(bmp|jpg|jpeg|png)$", re.I)
SEED = 42
RATIOS = (0.8, 0.1, 0.1)  # train / val / test


def md5_of(path: Path) -> str:
    """读文件字节算 MD5，分块避免大文件占内存。"""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_images(data_dir: Path) -> list[Path]:
    exts = ("*.bmp", "*.jpg", "*.jpeg", "*.png")
    files: list[Path] = []
    for ext in exts:
        files.extend(data_dir.glob(ext))
        files.extend(data_dir.glob(ext.upper()))
    # 去重（Windows 不区分大小写，glob 大小写两遍可能重复）
    seen: set[str] = set()
    uniq = []
    for p in files:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return sorted(uniq)


def build_records(data_dir: Path, ann_dir: Path, project_root: Path):
    """扫描图片，产出每条记录，并按 MD5 分组重复图。"""
    records = []
    for p in list_images(data_dir):
        m = IMG_NAME_RE.match(p.name)
        if not m:
            raise ValueError(f"无法识别类别前缀的图片名: {p.name}")
        cls = PREFIX_TO_CLASS.get(m.group(1).lower())
        if cls is None:
            raise ValueError(f"未知类别前缀 {m.group(1)} 于 {p.name}")
        xml_path = ann_dir / f"{p.stem}.xml"
        records.append(
            {
                "image_name": p.name,
                "class": cls,
                "md5": md5_of(p),
                # 统一用相对项目根的路径，换机器/换盘符不用改 CSV
                "image_rel": _relpath(p, project_root),
                "xml_rel": _relpath(xml_path, project_root),
                "xml_exists": xml_path.exists(),
            }
        )
    return records


def _relpath(path: Path, root: Path) -> str:
    """相对项目根的路径，统一用正斜杠；跨盘符时退回绝对路径。"""
    try:
        return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()
    except ValueError:
        return str(path.resolve())


def group_by_md5(records: list[dict]):
    """返回 groups: list[list[int]]，每组是 record 索引；同组图字节完全相同。"""
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        buckets[r["md5"]].append(i)
    return [v for v in buckets.values() if len(v) > 0]


def split_groups(groups: list[list[int]], records: list[dict], seed: int):
    """把「组」当作最小单位做分层划分，保证重复图不跨子集。"""
    # 每组取一个类别标签（同组图必然同类，因为来自同一类别前缀；
    # 若出现跨类同 MD5 属于异常，直接报错）
    group_labels = []
    for g in groups:
        labels = {records[i]["class"] for i in g}
        if len(labels) != 1:
            raise ValueError(f"MD5 相同但类别不同的异常组: {[records[i]['image_name'] for i in g]}")
        group_labels.append(labels.pop())

    # 第一刀：train vs (val+test) = 80% : 20%
    idx = list(range(len(groups)))
    train_idx, rest_idx = train_test_split(
        idx,
        test_size=RATIOS[1] + RATIOS[2],
        random_state=seed,
        shuffle=True,
        stratify=group_labels,
    )
    # 第二刀：rest 内 val : test = 1 : 1 => 整体 10% : 10%
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=0.5,
        random_state=seed,
        shuffle=True,
        stratify=[group_labels[i] for i in rest_idx],
    )
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def main():
    parser = argparse.ArgumentParser(description="NEU-DET 分层 8:1:1 划分（固定种子 + 重复图同组）")
    parser.add_argument(
        "--data-dir",
        default="../NEU surface defect database",
        help="图片目录（相对项目根或绝对路径）",
    )
    parser.add_argument("--ann-dir", default="data/annotations", help="VOC XML 标注目录")
    parser.add_argument("--out-dir", default="data/processed", help="CSV 输出目录")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子（默认 42）")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    data_dir = Path(args.data_dir).resolve()
    ann_dir = (project_root / args.ann_dir).resolve()
    out_dir = project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.is_dir():
        raise SystemExit(f"图片目录不存在: {data_dir}")
    if not ann_dir.is_dir():
        raise SystemExit(f"标注目录不存在: {ann_dir}（先跑 prepare_annotations.py）")

    seed = args.seed

    records = build_records(data_dir, ann_dir, project_root)
    groups = group_by_md5(records)
    split = split_groups(groups, records, seed)

    # 展开组 -> 每条记录的 split
    split_of: dict[int, str] = {}
    for name, gidx in split.items():
        for i in gidx:
            for r_idx in groups[i]:
                if r_idx in split_of:
                    raise AssertionError(f"记录 {r_idx} 被分配到多个子集")
                split_of[r_idx] = name
    assert len(split_of) == len(records), "有记录未被划分"

    for r, idx in zip(records, range(len(records))):
        r["split"] = split_of[idx]

    df = pd.DataFrame(records)[
        ["image_name", "class", "split", "image_rel", "xml_rel", "xml_exists", "md5"]
    ].sort_values(["class", "image_name"]).reset_index(drop=True)

    # 落到 CSV
    df.to_csv(out_dir / "split.csv", index=False, encoding="utf-8-sig")
    for name in ("train", "val", "test"):
        df[df["split"] == name].to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    # 报告
    per_class_split = {
        cls: {name: int(((df["class"] == cls) & (df["split"] == name)).sum()) for name in split}
        for cls in sorted(df["class"].unique())
    }
    dup_groups = []
    for g in groups:
        if len(g) > 1:
            names = [records[i]["image_name"] for i in g]
            targets = [split_of[i] for i in g]
            assert len(set(targets)) == 1, f"重复图跨子集: {names} -> {targets}"
            dup_groups.append({"images": names, "split": targets[0], "class": records[g[0]]["class"]})

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "data_dir": str(data_dir),
        "ann_dir": str(ann_dir),
        "total_images": len(df),
        "total_groups": len(groups),
        "ratios": list(RATIOS),
        "per_class_split": per_class_split,
        "split_total": {name: int((df["split"] == name).sum()) for name in split},
        "duplicate_groups_kept_together": dup_groups,
        "xml_missing": int((~df["xml_exists"]).sum()),
        "outputs": [
            "data/processed/split.csv",
            "data/processed/train.csv",
            "data/processed/val.csv",
            "data/processed/test.csv",
        ],
    }
    report_path = project_root / "results" / "split_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 命令行输出摘要
    print(f"划分完成：{len(df)} 张图，{len(groups)} 个 MD5 组，seed={SEED}")
    print(f"{'类别':<18}{'train':>8}{'val':>8}{'test':>8}")
    for cls, counts in per_class_split.items():
        print(f"{cls:<18}{counts['train']:>8}{counts['val']:>8}{counts['test']:>8}")
    print("-" * 42)
    total = report["split_total"]
    print(f"{'合计':<18}{total['train']:>8}{total['val']:>8}{total['test']:>8}")
    print(f"\n重复图组（已绑同一子集）: {dup_groups}")
    print(f"缺失 XML: {report['xml_missing']}")
    print(f"报告: {report_path}")


if __name__ == "__main__":
    main()
