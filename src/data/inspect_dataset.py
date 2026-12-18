#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NEU-DET 数据体检脚本（零第三方依赖，标准库实现）

适配本次实际数据形态：官网图片库把 6 类共 1800 张 200x200 8bit 灰度 BMP
平铺在一个文件夹里，靠文件名前缀区分；不含 XML 标注。

检查项：
  1. 图片总数、按前缀/类别统计张数
  2. 尺寸分布、位深/灰度信息（读文件头，不解码整图）
  3. MD5 重复图片
  4. 是否存在 VOC XML 标注（决定 ROI 消融能否做）
  5. 无法识别的异常文件

用法：
    python src/data/inspect_dataset.py --data-dir "D:/Project/NEU_DET_project/NEU surface defect database"
    python src/data/inspect_dataset.py --data-dir <dir> --out results/data_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# 文件名前缀 -> 类别全名（NEU-DET 官网命名）
PREFIX2CLASS = {
    "Cr": "crazing",
    "In": "inclusion",
    "Pa": "patches",
    "PS": "pitted_surface",
    "RS": "rolled-in_scale",
    "Sc": "scratches",
}
IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
NAME_RE = re.compile(r"^([A-Za-z]+)_(\d+)\.(bmp|jpg|jpeg|png|tif|tiff)$", re.I)
SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
               0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def project_root() -> Path:
    # src/data/inspect_dataset.py -> parents[2] 是项目根
    return Path(__file__).resolve().parents[2]


def resolve(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (project_root() / p)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root()))
    except ValueError:
        return str(path)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_header_info(path: Path):
    """只读文件头，返回 (width, height, desc)，不解码整图。"""
    with path.open("rb") as f:
        head = f.read(64)
    if head.startswith(b"BM"):
        import struct
        with path.open("rb") as f:
            raw = f.read(54)
        w, h = struct.unpack_from("<ii", raw, 18)
        bits = struct.unpack_from("<H", raw, 28)[0]
        desc = "8bit-gray/palette" if bits == 8 else f"{bits}bit"
        return abs(w), abs(h), desc
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        with path.open("rb") as f:
            f.seek(16)
            hdr = f.read(10)
        w = int.from_bytes(hdr[0:4], "big")
        h = int.from_bytes(hdr[4:8], "big")
        ct = hdr[9]
        cmap = {0: "gray", 2: "rgb", 3: "palette", 4: "gray+alpha", 6: "rgba"}
        return w, h, cmap.get(ct, f"ct={ct}")
    if head.startswith(b"\xff\xd8"):
        with path.open("rb") as f:
            data = f.read()
        i, n = 2, len(data)
        while i < n - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > n:
                break
            seg_len = int.from_bytes(data[i:i + 2], "big")
            if marker in SOF_MARKERS and seg_len >= 8:
                h = int.from_bytes(data[i + 3:i + 5], "big")
                w = int.from_bytes(data[i + 5:i + 7], "big")
                nc = data[i + 7]
                return w, h, {1: "gray", 3: "rgb", 4: "cmyk"}.get(nc, f"ch={nc}")
            i += seg_len if seg_len >= 2 else 1
        raise ValueError("JPEG 中未找到 SOF 标记")
    if head.startswith((b"GIF87a", b"GIF89a")):
        with path.open("rb") as f:
            f.seek(6)
            raw = f.read(4)
        return int.from_bytes(raw[0:2], "little"), int.from_bytes(raw[2:4], "little"), "gif"
    raise ValueError("未知图片格式")


def infer_prefix(name: str):
    m = NAME_RE.match(name)
    return (m.group(1), m.group(2)) if m else (None, None)


def scan(data_dir: Path, max_examples: int) -> dict:
    images = sorted(p for p in data_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXTS)
    xmls = sorted(p for p in data_dir.iterdir()
                  if p.is_file() and p.suffix.lower() == ".xml")
    other_files = sorted(p.name for p in data_dir.iterdir()
                         if p.is_file() and p not in images and p not in xmls)

    prefix_counter = Counter()
    class_counter = Counter()
    dim_counter = Counter()
    desc_counter = Counter()
    md5_map = defaultdict(list)
    bad_name = []
    unreadable = []

    for p in images:
        prefix, _idx = infer_prefix(p.name)
        if prefix is None or prefix not in PREFIX2CLASS:
            bad_name.append(p.name)
        else:
            prefix_counter[prefix] += 1
            class_counter[PREFIX2CLASS[prefix]] += 1
        try:
            w, h, desc = image_header_info(p)
            dim_counter[f"{w}x{h}"] += 1
            desc_counter[desc] += 1
        except Exception as e:  # noqa: BLE001 - 体检脚本要记录坏文件而不是崩掉
            unreadable.append({"file": p.name, "error": str(e)})
        md5_map[md5_of(p)].append(p.name)

    dup_groups = [names for names in md5_map.values() if len(names) > 1]
    dup_groups.sort(key=len, reverse=True)

    # XML 标注检查：存在则解析类别与框数，不存在则明确记录 ROI 消融不可用
    xml_info = {"count": len(xmls), "object_class_counts": {},
                "boxes_per_image": {}, "bad_boxes": [], "size_mismatch": []}
    if xmls:
        obj_counter = Counter()
        box_counts = []
        for xp in xmls:
            try:
                root = ET.parse(xp).getroot()
                objs = root.findall("object")
                box_counts.append(len(objs))
                for obj in objs:
                    ne = obj.find("name")
                    name = ne.text.strip() if ne is not None and ne.text else None
                    obj_counter[name] += 1
            except Exception as e:  # noqa: BLE001
                xml_info["bad_boxes"].append({"file": xp.name, "error": str(e)})
        xml_info["object_class_counts"] = dict(obj_counter)
        if box_counts:
            xml_info["boxes_per_image"] = {
                "min": min(box_counts), "max": max(box_counts),
                "avg": round(sum(box_counts) / len(box_counts), 2),
                "zero_box_images": sum(1 for c in box_counts if c == 0),
            }

    expected = {c: 300 for c in PREFIX2CLASS.values()}
    class_ok = all(class_counter[c] == 300 for c in expected)
    warnings = []
    if not class_ok:
        warnings.append("类别张数不是每类 300，请核对是否下载完整")
    if not xmls:
        warnings.append("未发现 VOC XML 标注，ROI 裁剪消融实验无法进行（整图分类不受影响）")
    if bad_name:
        warnings.append(f"有 {len(bad_name)} 个图片文件名不符合前缀_序号.bmp 约定")
    if dup_groups:
        warnings.append(f"发现 {len(dup_groups)} 组 MD5 重复图片，划分时需按同源处理")
    if unreadable:
        warnings.append(f"有 {len(unreadable)} 张图片文件头无法解析")

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": rel(data_dir),
        "status": "ok" if images else "no_data",
        "summary": {
            "total_images": len(images),
            "expected_total": 1800,
            "class_balance_ok": class_ok,
            "xml_annotations_available": bool(xmls),
            "roi_ablation_ready": bool(xmls),
        },
        "per_prefix": dict(sorted(prefix_counter.items())),
        "per_class": dict(sorted(class_counter.items())),
        "dimensions": dict(dim_counter),
        "color_depth": dict(desc_counter),
        "duplicate_groups": dup_groups[:max_examples],
        "duplicate_group_count": len(dup_groups),
        "xml": xml_info,
        "unrecognized_image_names": bad_name[:max_examples],
        "unreadable_images": unreadable[:max_examples],
        "other_non_image_files": other_files[:max_examples],
        "warnings": warnings,
    }


def print_report(r: dict) -> None:
    print("=" * 60)
    print("NEU-DET 数据体检报告")
    print("=" * 60)
    print(f"数据目录: {r['data_dir']}")
    print(f"图片总数: {r['summary']['total_images']} / 期望 {r['summary']['expected_total']}")
    print("\n按类别张数:")
    for cls, n in r["per_class"].items():
        mark = "OK" if n == 300 else "!!"
        print(f"  [{mark}] {cls:<18} {n:>4}")
    print("\n尺寸分布:", r["dimensions"])
    print("位深/通道:", r["color_depth"])
    print(f"\nMD5 重复组: {r['duplicate_group_count']}")
    for g in r["duplicate_groups"]:
        print("  -", ", ".join(g))
    print(f"\nXML 标注: {r['xml']['count']} 个 -> ROI 消融: "
          f"{'可做' if r['xml']['count'] else '不可做'}")
    if r["unrecognized_image_names"]:
        print("异常文件名:", r["unrecognized_image_names"])
    if r["unreadable_images"]:
        print("无法解析的图片:", r["unreadable_images"])
    if r["other_non_image_files"]:
        print("非图片文件:", r["other_non_image_files"])
    print("\n警告:")
    for w in r["warnings"]:
        print("  -", w)
    print("=" * 60)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NEU-DET 数据体检（零第三方依赖）")
    ap.add_argument("--data-dir", required=True, help="图片所在目录")
    ap.add_argument("--out", default="results/data_check.json", help="结果 JSON 路径")
    ap.add_argument("--max-examples", type=int, default=10, help="明细最多列几条")
    args = ap.parse_args(argv)

    data_dir = resolve(args.data_dir)
    if not data_dir.is_dir():
        print(f"[ERROR] 目录不存在: {data_dir}", file=sys.stderr)
        return 2
    result = scan(data_dir, args.max_examples)
    print_report(result)

    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
