#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导入 NEU-DET 的 VOC XML 标注并做全量配对校验。

来源：Zenodo NEU-DET.zip（records/21867307），与本地官网 BMP 图片同源，
仅命名不同：crazing_1.xml  <->  Cr_1.bmp。

流程：
  1. 从 zip 里读出 ANNOTATIONS/*.xml（不落盘原始全称文件名）
  2. 按 类别全名 -> 前缀 重命名，写入 data/annotations/
  3. 全量校验：1800 个 XML 与 1800 张 BMP 一一对应、尺寸一致、含有效框
  4. 结果写入 results/annotations_check.json

用法：
    python src/data/prepare_annotations.py --zip /tmp/neu-annot/NEU-DET.zip \
        --image-dir "../NEU surface defect database" --out-dir data/annotations
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

# 类别全名 -> 本地文件名前缀（与 inspect_dataset.py 保持一致）
CLASS2PREFIX = {
    "crazing": "Cr",
    "inclusion": "In",
    "patches": "Pa",
    "pitted_surface": "PS",
    "rolled-in_scale": "RS",
    "scratches": "Sc",
}
# 类别名可能含连字符，如 rolled-in_scale，故字符类需包含 -
XML_NAME_RE = re.compile(r"^([a-z_-]+)_(\d+)\.xml$", re.I)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (project_root() / path)


def parse_voc(root: ET.Element) -> dict:
    size_el = root.find("size")
    w = h = None
    if size_el is not None:
        we, he = size_el.find("width"), size_el.find("height")
        if we is not None and we.text:
            w = int(we.text)
        if he is not None and he.text:
            h = int(he.text)
    objects = []
    for obj in root.findall("object"):
        ne = obj.find("name")
        name = ne.text.strip() if ne is not None and ne.text else None
        box = {}
        bb = obj.find("bndbox")
        if bb is not None:
            for tag in ("xmin", "ymin", "xmax", "ymax"):
                el = bb.find(tag)
                try:
                    box[tag] = float(el.text) if el is not None and el.text else None
                except ValueError:
                    box[tag] = None
        difficult = 0
        de = obj.find("difficult")
        if de is not None and de.text:
            try:
                difficult = int(de.text)
            except ValueError:
                pass
        bad = any(v is None for v in box.values()) or (
            box.get("xmax", 0) <= box.get("xmin", 0)
            or box.get("ymax", 0) <= box.get("ymin", 0)
        )
        objects.append({"name": name, "box": box, "difficult": difficult, "bad": bad})
    return {"w": w, "h": h, "objects": objects}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导入并校验 NEU-DET VOC XML 标注")
    ap.add_argument("--zip", required=True, help="Zenodo NEU-DET.zip 路径")
    ap.add_argument("--image-dir", required=True, help="本地 BMP 图片目录")
    ap.add_argument("--out-dir", default="data/annotations", help="XML 输出目录")
    ap.add_argument("--out", default="results/annotations_check.json", help="校验结果 JSON")
    args = ap.parse_args(argv)

    zip_path = resolve(args.zip)
    image_dir = resolve(args.image_dir)
    out_dir = resolve(args.out_dir)
    if not zip_path.is_file():
        print(f"[ERROR] zip 不存在: {zip_path}", file=sys.stderr)
        return 2
    if not image_dir.is_dir():
        print(f"[ERROR] 图片目录不存在: {image_dir}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    renamed, skipped, errors = [], [], []
    with zipfile.ZipFile(zip_path) as z:
        xml_names = [n for n in z.namelist()
                     if "/ANNOTATIONS/" in n and n.lower().endswith(".xml")]
        for zn in sorted(xml_names):
            stem_name = Path(zn).name  # e.g. crazing_1.xml
            m = XML_NAME_RE.match(stem_name)
            if not m or m.group(1) not in CLASS2PREFIX:
                skipped.append(stem_name)
                continue
            cls, idx = m.group(1), m.group(2)
            new_name = f"{CLASS2PREFIX[cls]}_{idx}.xml"
            try:
                ET.fromstring(z.read(zn))  # 先验证 XML 合法
                (out_dir / new_name).write_bytes(z.read(zn))
                renamed.append({"src": stem_name, "dst": new_name})
            except Exception as e:  # noqa: BLE001
                errors.append({"file": stem_name, "error": str(e)})

    # 全量配对校验
    xml_files = sorted(out_dir.glob("*.xml"))
    bmp_files = sorted(image_dir.glob("*.bmp"))
    xml_stems = {p.stem for p in xml_files}
    bmp_stems = {p.stem for p in bmp_files}

    missing_xml = sorted(bmp_stems - xml_stems)
    extra_xml = sorted(xml_stems - bmp_stems)

    class_counter = Counter()
    box_counts = []
    size_mismatch = []
    bad_boxes = []
    for xf in xml_files:
        try:
            parsed = parse_voc(ET.parse(xf).getroot())
        except Exception as e:  # noqa: BLE001
            bad_boxes.append({"file": xf.name, "error": str(e)})
            continue
        bmp = image_dir / (xf.stem + ".bmp")
        if bmp.exists():
            # 只读文件头取尺寸（复用 image_header 逻辑的轻量版）
            with bmp.open("rb") as f:
                raw = f.read(26)
            import struct
            bw, bh = struct.unpack_from("<ii", raw, 18)
            bw, bh = abs(bw), abs(bh)
            if parsed["w"] != bw or parsed["h"] != bh:
                size_mismatch.append({
                    "file": xf.name,
                    "xml": [parsed["w"], parsed["h"]],
                    "image": [bw, bh],
                })
        for obj in parsed["objects"]:
            if obj["name"]:
                class_counter[obj["name"]] += 1
            if obj["bad"]:
                bad_boxes.append({"file": xf.name, "box": obj["box"]})
        box_counts.append(len([o for o in parsed["objects"] if not o["bad"]]))

    all_ok = (
        len(xml_files) == 1800
        and not missing_xml and not extra_xml
        and not size_mismatch and not bad_boxes and not errors
    )

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_zip": str(zip_path),
        "xml_dir": str(out_dir),
        "image_dir": str(image_dir),
        "status": "ok" if all_ok else "check_failed",
        "summary": {
            "xml_written": len(renamed),
            "xml_files": len(xml_files),
            "bmp_files": len(bmp_files),
            "pairs_matched": len(xml_stems & bmp_stems),
            "roi_ablation_ready": all_ok,
            "total_valid_boxes": sum(box_counts),
        },
        "object_class_counts": dict(sorted(class_counter.items())),
        "boxes_per_image": {
            "min": min(box_counts) if box_counts else 0,
            "max": max(box_counts) if box_counts else 0,
            "avg": round(sum(box_counts) / len(box_counts), 2) if box_counts else 0,
        },
        "missing_xml": missing_xml[:20],
        "extra_xml": extra_xml[:20],
        "size_mismatch": size_mismatch[:20],
        "bad_boxes": bad_boxes[:20],
        "parse_errors": errors[:20],
        "skipped_zip_entries": skipped[:20],
        "rename_sample": renamed[:5],
    }

    # 打印报告
    print("=" * 60)
    print("VOC XML 标注导入与配对校验")
    print("=" * 60)
    print(f"XML 写入: {result['summary']['xml_written']} 个 -> {out_dir}")
    print(f"配对成功: {result['summary']['pairs_matched']} / 1800")
    print("框类别分布:", result["object_class_counts"])
    print("每图框数:", result["boxes_per_image"])
    print(f"缺失 XML: {len(missing_xml)} | 多余 XML: {len(extra_xml)}")
    print(f"尺寸不符: {len(size_mismatch)} | 异常框: {len(bad_boxes)} | 解析错误: {len(errors)}")
    print(f"ROI 消融: {'可做' if all_ok else '不可做（见校验结果）'}")
    print("=" * 60)

    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入: {out_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
