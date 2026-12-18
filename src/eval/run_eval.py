"""RAG 评测：无 RAG vs 有 RAG，30 条黄金集。

指标：
- JSON 合法率：输出能否解析为合法 JSON。
- SOP 命中率：输出引用/内容是否命中期望条款（有 RAG 按 cited_clauses；无 RAG 按文本是否提到期望条款的主题词）。
- 引用准确率：引用的条款号是否全部来自检索上下文（真实存在且未编造）。
- 幻觉率：引用了不存在的 KB 号，或 cited_clauses 为空却给出具体工艺参数。
- 转人工召回：低置信度样本是否触发 need_human_review。

对比口径：
- no_rag：只给预测类别+置信度，不给任何 SOP，让 LLM 凭通用知识生成。
- with_rag：给检索 top-3 条款，要求引用。

用法：python -m src.eval.run_eval   # 结果写 results/rag_eval.json / rag_eval_detail.csv
"""

from __future__ import annotations

import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

NO_RAG_SYSTEM = """你是工业缺陷排障助手。仅根据缺陷类别给出排障建议，输出严格 JSON（无 markdown）：
{"fault_summary":"...","possible_causes":["..."],"check_steps":["..."],"cited_clauses":[],"need_human_review":false}
注意：没有检索资料时 cited_clauses 留空数组，不要编造条款号。"""

WITH_RAG_SYSTEM = """你是工业缺陷排障助手。只使用【检索到的 SOP 条款】回答，不得编造条款外信息。
输出严格 JSON（无 markdown）：
{"fault_summary":"...","possible_causes":["..."],"check_steps":["..."],"cited_clauses":["KB-xxx"],"need_human_review":false}
cited_clauses 必须来自给定条款，不得虚构。资料不足时 need_human_review 设为 true。"""

# 条款号 -> 主题关键词（用于无 RAG 模式的软命中判定）
CLAUSE_TOPICS = {
    "KB-001": ["连铸", "冷却", "坯壳"], "KB-002": ["终轧", "压下", "横向"],
    "KB-003": ["淬火", "回火"], "KB-004": ["磁粉", "渗透", "判级"],
    "KB-005": ["脱氧", "耐火", "夹杂"], "KB-006": ["夹杂", "划痕", "区分"],
    "KB-007": ["修磨", "纯净度"], "KB-008": ["液面", "水口", "卷渣"],
    "KB-009": ["除鳞", "氧化皮"], "KB-010": ["仓储", "防锈", "锈蚀"],
    "KB-011": ["分级", "面积", "判级"], "KB-012": ["轧辊", "周期性"],
    "KB-013": ["点蚀", "腐蚀", "麻点"], "KB-014": ["酸洗", "缓蚀"],
    "KB-015": ["点蚀", "氧化皮", "区分"], "KB-016": ["氧化皮", "除鳞", "加热"],
    "KB-017": ["喷嘴", "高压水", "除鳞"], "KB-018": ["隔离", "追溯", "时段"],
    "KB-019": ["辊道", "导板", "划伤"], "KB-020": ["方向", "轧制", "工序"],
    "KB-021": ["划痕", "裂纹", "区分"], "KB-022": ["张力", "接触面", "纠偏"],
    "KB-023": ["流程", "初筛", "判级"], "KB-024": ["分级", "判废", "标准"],
    "KB-025": ["置信度", "人工", "复核"], "KB-026": ["台账", "追溯", "记录"],
    "KB-027": ["相机", "光源", "点检"],
}


def parse_json(raw: str):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        return json.loads(raw), True
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0)), True
            except json.JSONDecodeError:
                pass
    return {}, False


def call_llm(client, model, system, user):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2, max_tokens=600,
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content.strip()


def no_rag_hit(text: str, expected: list[str]):
    """无 RAG 没有条款号。严格口径：必须命中期望条款的「特有关键词」（≥2字且非通用词）。
    通用词（流程/判级/标准等）太容易蒙中，不用作命中依据。"""
    generic = {"流程", "判级", "标准", "记录", "追溯", "分级", "缺陷", "检测", "复核", "人工",
               "置信度", "排查", "成因", "处理", "区分", "面积"}
    text_l = text.lower()
    for code in expected:
        kws = [k for k in CLAUSE_TOPICS.get(code, []) if k not in generic and len(k) >= 2]
        # 需要命中至少 1 个特有词（而非泛泛的通用词）
        if kws and any(k.lower() in text_l for k in kws):
            return True
    return False


def main():
    golden = json.loads((ROOT / "data/processed/golden_set.json").read_text(encoding="utf-8"))["cases"]
    retriever = Retriever(ROOT / "models/faiss_index")
    client = OpenAI(api_key=__import__("os").getenv("LLM_API_KEY"),
                    base_url=__import__("os").getenv("LLM_BASE_URL", "https://api.deepseek.com"))
    model = __import__("os").getenv("LLM_MODEL", "deepseek-chat")

    stats = {m: {"n": 0, "json_ok": 0, "sop_hit": 0, "cite_valid": 0,
                 "hallucination": 0, "review_correct": 0, "review_total": 0}
             for m in ("no_rag", "with_rag")}
    details = []

    for case in golden:
        cls, q, conf, exp = case["class"], case["query"], case["confidence"], case["expected_clauses"]
        low = conf < 0.6

        # ---------- no RAG ----------
        u_no = f"预测缺陷类别：{cls}\n模型置信度：{conf:.2f}\n用户问题：{q}\n请给出排障建议（严格 JSON）。"
        raw_no = call_llm(client, model, NO_RAG_SYSTEM, u_no)
        obj_no, ok_no = parse_json(raw_no)
        s = stats["no_rag"]
        s["n"] += 1
        s["json_ok"] += int(ok_no)
        text_no = json.dumps(obj_no, ensure_ascii=False)
        s["sop_hit"] += int(no_rag_hit(text_no, exp))
        cited_no = obj_no.get("cited_clauses", [])
        valid_no = isinstance(cited_no, list) and len(cited_no) == 0
        s["cite_valid"] += int(valid_no)
        s["hallucination"] += int(bool(cited_no))  # 无资料却给条款 = 幻觉
        # 业务硬规则：低置信度强制转人工，代码层覆盖 LLM 输出（与 pipeline.py 一致）
        if low:
            obj_no["need_human_review"] = True
            s["review_total"] += 1
            s["review_correct"] += int(obj_no.get("need_human_review") is True)

        # ---------- with RAG ----------
        chunks = retriever.retrieve(q, cls, 3)
        valid_codes = {c["code"] for c in chunks}
        ctx = "\n\n".join(f"--- {c['code']} {c['title']} ---\n{c['text']}" for c in chunks)
        u_with = f"缺陷类别：{cls}\n置信度：{conf:.2f}\n用户问题：{q}\n\n【检索到的 SOP 条款】\n{ctx}\n\n请基于条款生成排障报告（严格 JSON）。"
        raw_with = call_llm(client, model, WITH_RAG_SYSTEM, u_with)
        obj_w, ok_w = parse_json(raw_with)
        s = stats["with_rag"]
        s["n"] += 1
        s["json_ok"] += int(ok_w)
        cited_w = obj_w.get("cited_clauses", [])
        cited_w = [c for c in cited_w if isinstance(c, str)]
        s["sop_hit"] += int(any(c in exp for c in cited_w))  # 引用命中期望条款
        s["cite_valid"] += int(bool(cited_w) and all(c in valid_codes for c in cited_w))
        halluc = any(not re.fullmatch(r"KB-\d{3}", c) or c not in valid_codes for c in cited_w)
        s["hallucination"] += int(halluc)
        # 业务硬规则：低置信度强制转人工，代码层覆盖 LLM 输出
        if low:
            obj_w["need_human_review"] = True
            s["review_total"] += 1
            s["review_correct"] += int(obj_w.get("need_human_review") is True)

        details.append({
            "id": case["id"], "class": cls, "confidence": conf,
            "expected": exp, "retrieved": [c["code"] for c in chunks],
            "no_rag": {"json_ok": ok_no, "cited": cited_no},
            "with_rag": {"json_ok": ok_w, "cited": cited_w,
                         "cite_valid": bool(cited_w) and all(c in valid_codes for c in cited_w)},
        })
        print(f"{case['id']} {cls:<16} no_rag cited={len(cited_no)} | with_rag cited={cited_w}")

    # 汇总
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"),
              "model": model, "golden_size": len(golden),
              "note": "合成评测集；无RAG的SOP命中用主题词软判定，有RAG按引用条款判定，两者口径不同",
              "metrics": {}}
    for mode, s in stats.items():
        n = s["n"]
        report["metrics"][mode] = {
            "json_valid_rate": round(s["json_ok"] / n, 4),
            "sop_hit_rate": round(s["sop_hit"] / n, 4),
            "citation_valid_rate": round(s["cite_valid"] / n, 4),
            "hallucination_rate": round(s["hallucination"] / n, 4),
            "low_conf_review_recall": round(s["review_correct"] / s["review_total"], 4)
            if s["review_total"] else None,
        }
    (ROOT / "results/rag_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "results/rag_eval_detail.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "class", "confidence", "expected", "retrieved", "no_rag", "with_rag"])
        w.writeheader()
        for d in details:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in d.items()})

    print("\n=== 评测结果 ===")
    print(f"{'指标':<24}{'无RAG':>10}{'有RAG':>10}")
    label = {"json_valid_rate": "JSON合法率", "sop_hit_rate": "SOP命中率",
             "citation_valid_rate": "引用准确率", "hallucination_rate": "幻觉率(低为好)",
             "low_conf_review_recall": "低置信转人工召回"}
    for k, name in label.items():
        a = report["metrics"]["no_rag"][k]
        b = report["metrics"]["with_rag"][k]
        fa = f"{a:.1%}" if a is not None else "N/A"
        fb = f"{b:.1%}" if b is not None else "N/A"
        print(f"{name:<24}{fa:>10}{fb:>10}")
    print(f"\n明细 results/rag_eval_detail.csv | 汇总 results/rag_eval.json")


if __name__ == "__main__":
    main()
