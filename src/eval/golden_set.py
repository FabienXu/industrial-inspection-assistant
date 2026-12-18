"""黄金测试集：30 条缺陷排障问答，每条带期望命中的 KB 条款号。

- 覆盖 6 类缺陷 × 每类 4 条 + 6 条通用/低置信度场景。
- expected_clauses 来自 docs/kb 中人工判定的最相关条款，用于评测引用准确率与 SOP 命中率。
- 明确：这是为演示 RAG 链路构造的合成评测集，非真实产线数据。
"""

from __future__ import annotations

import json
from pathlib import Path

GOLDEN = [
    # crazing
    {"id": "G01", "class": "crazing", "query": "钢材表面出现网状龟裂细纹，连铸环节可能是什么原因？", "expected_clauses": ["KB-001", "KB-004"], "confidence": 0.91},
    {"id": "G02", "class": "crazing", "query": "终轧温度过低导致横向开裂如何在线识别？", "expected_clauses": ["KB-002"], "confidence": 0.88},
    {"id": "G03", "class": "crazing", "query": "淬火后工件出现沿组织方向的裂纹，怎么排查？", "expected_clauses": ["KB-003"], "confidence": 0.86},
    {"id": "G04", "class": "crazing", "query": "发现疑似裂纹，如何做深度检测和判级？", "expected_clauses": ["KB-004", "KB-024"], "confidence": 0.79},
    # inclusion
    {"id": "G05", "class": "inclusion", "query": "钢表面有点状异色斑点，非金属夹杂从哪来？", "expected_clauses": ["KB-005"], "confidence": 0.90},
    {"id": "G06", "class": "inclusion", "query": "怎么区分表面夹杂和机械划痕？", "expected_clauses": ["KB-006", "KB-021"], "confidence": 0.84},
    {"id": "G07", "class": "inclusion", "query": "表面夹杂能否修磨去除，如何预防？", "expected_clauses": ["KB-007"], "confidence": 0.87},
    {"id": "G08", "class": "inclusion", "query": "连铸结晶器液面波动造成条带状夹杂如何排查？", "expected_clauses": ["KB-008"], "confidence": 0.82},
    # patches
    {"id": "G09", "class": "patches", "query": "表面出现暗色鱼鳞状斑块，是不是氧化皮压入？", "expected_clauses": ["KB-009", "KB-016"], "confidence": 0.89},
    {"id": "G10", "class": "patches", "query": "仓储潮湿导致表面黄褐色锈蚀斑块怎么处理？", "expected_clauses": ["KB-010"], "confidence": 0.85},
    {"id": "G11", "class": "patches", "query": "斑块类缺陷如何按面积和深度分级？", "expected_clauses": ["KB-011", "KB-024"], "confidence": 0.83},
    {"id": "G12", "class": "patches", "query": "带钢表面周期性斑块，是不是轧辊印迹？", "expected_clauses": ["KB-012"], "confidence": 0.80},
    # pitted_surface
    {"id": "G13", "class": "pitted_surface", "query": "表面密集麻点凹坑，点蚀是怎么形成的？", "expected_clauses": ["KB-013"], "confidence": 0.88},
    {"id": "G14", "class": "pitted_surface", "query": "酸洗后表面发暗有均匀麻点，是不是过酸洗？", "expected_clauses": ["KB-014"], "confidence": 0.86},
    {"id": "G15", "class": "pitted_surface", "query": "点蚀和氧化皮压入怎么区分？", "expected_clauses": ["KB-015"], "confidence": 0.81},
    {"id": "G16", "class": "pitted_surface", "query": "麻点深度超标的产品如何判废？", "expected_clauses": ["KB-013", "KB-024"], "confidence": 0.78},
    # rolled-in_scale
    {"id": "G17", "class": "rolled-in_scale", "query": "灰黑色条带状氧化皮压入是怎么产生的？", "expected_clauses": ["KB-016"], "confidence": 0.90},
    {"id": "G18", "class": "rolled-in_scale", "query": "除鳞喷嘴堵塞导致周期性氧化皮带如何排查？", "expected_clauses": ["KB-017"], "confidence": 0.87},
    {"id": "G19", "class": "rolled-in_scale", "query": "发现批量氧化皮压入，如何定位故障时段并隔离？", "expected_clauses": ["KB-018"], "confidence": 0.84},
    {"id": "G20", "class": "rolled-in_scale", "query": "加热炉温度过高造成氧化皮压入如何调整工艺？", "expected_clauses": ["KB-016", "KB-011"], "confidence": 0.79},
    # scratches
    {"id": "G21", "class": "scratches", "query": "带钢表面连续细长划痕，机械来源是什么？", "expected_clauses": ["KB-019"], "confidence": 0.89},
    {"id": "G22", "class": "scratches", "query": "如何根据划痕方向判断是哪道工序造成的？", "expected_clauses": ["KB-020"], "confidence": 0.85},
    {"id": "G23", "class": "scratches", "query": "划痕和裂纹如何区分，避免过度判废？", "expected_clauses": ["KB-021", "KB-006"], "confidence": 0.83},
    {"id": "G24", "class": "scratches", "query": "如何在线防护减少划伤发生率？", "expected_clauses": ["KB-022"], "confidence": 0.86},
    # general / low confidence
    {"id": "G25", "class": "general", "query": "钢材表面缺陷检测的标准作业流程是什么？", "expected_clauses": ["KB-023"], "confidence": 0.93},
    {"id": "G26", "class": "general", "query": "AI 判别置信度低时应该怎么处理？", "expected_clauses": ["KB-025"], "confidence": 0.55},
    {"id": "G27", "class": "general", "query": "缺陷分级判废的基本原则是什么？", "expected_clauses": ["KB-024"], "confidence": 0.90},
    {"id": "G28", "class": "general", "query": "如何建立缺陷数据台账支撑工艺追溯？", "expected_clauses": ["KB-026"], "confidence": 0.88},
    {"id": "G29", "class": "general", "query": "检测相机和光源如何日常点检？", "expected_clauses": ["KB-027"], "confidence": 0.87},
    {"id": "G30", "class": "crazing", "query": "缺陷图像模糊，模型难以判断具体类别怎么办？", "expected_clauses": ["KB-025", "KB-023"], "confidence": 0.42},
]


def main():
    root = Path(__file__).resolve().parents[2]
    out = root / "data" / "processed" / "golden_set.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": "合成评测集，用于演示 RAG 检索与引用评测，非真实产线数据",
        "total": len(GOLDEN),
        "cases": GOLDEN,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"黄金集 {len(GOLDEN)} 条 -> {out}")


if __name__ == "__main__":
    main()
