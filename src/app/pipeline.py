"""端到端 pipeline：预测类别+置信度 → 检索 SOP → LLM 生成结构化报告。

- LLM 走 OpenAI 兼容接口（DeepSeek / qwen-plus 由 .env 配置）。
- 强制 JSON 输出：故障摘要 / 可能原因 / 排查步骤 / 引用条款号 / 是否需人工复核。
- 业务规则：置信度 < 阈值(0.6) → 强制 need_human_review=true。
- 确定性判断（视觉模型）与知识推理（RAG+LLM）解耦。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

SYSTEM_PROMPT = """你是工业钢材表面缺陷排障助手。只使用【检索到的 SOP 条款】回答，不得编造条款中不存在的信息。
输出严格 JSON（不要 markdown 代码块、不要多余文字），字段：
{
  "fault_summary": "故障摘要，1-2 句",
  "possible_causes": ["可能原因1", "可能原因2"],
  "check_steps": ["排查步骤1", "排查步骤2"],
  "cited_clauses": ["KB-xxx", "KB-xxx"],
  "need_human_review": true/false
}
cited_clauses 必须来自给定条款号，不得虚构。若检索内容不足以回答，need_human_review 设为 true。"""

USER_TEMPLATE = """预测缺陷类别：{cls}（{cls_cn}）
模型置信度：{conf:.3f}

【检索到的 SOP 条款】
{context}

请基于以上条款生成排障报告（严格 JSON）。"""


class Pipeline:
    def __init__(self, index_dir: Path | None = None):
        idx = index_dir or (ROOT / "models" / "faiss_index")
        self.retriever = Retriever(idx)
        self.client = OpenAI(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        )
        self.model = os.getenv("LLM_MODEL", "deepseek-chat")
        self.threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
        self.top_k = int(os.getenv("TOP_K", "3"))
        self.cls_cn = {"crazing": "裂纹", "inclusion": "夹杂", "patches": "斑块",
                       "pitted_surface": "点蚀表面", "rolled-in_scale": "氧化皮压入",
                       "scratches": "划痕"}

    def _context(self, chunks):
        return "\n\n".join(
            f"--- {c['code']} {c['title']} ---\n{c['text']}" for c in chunks
        )

    def run(self, defect_class: str, confidence: float, query: str = ""):
        query = query or f"{self.cls_cn.get(defect_class, defect_class)} 成因 排查 处理"
        chunks = self.retriever.retrieve(query, defect_class, self.top_k)
        prompt = USER_TEMPLATE.format(
            cls=defect_class, cls_cn=self.cls_cn.get(defect_class, defect_class),
            conf=confidence, context=self._context(chunks))

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=800,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content.strip()
        result = self._parse_json(raw)

        # 业务规则覆盖：低置信度强制转人工
        low_conf = confidence < self.threshold
        if low_conf:
            result["need_human_review"] = True

        valid_codes = {c["code"] for c in chunks}
        cited = result.get("cited_clauses", [])
        result["cited_clauses_valid"] = all(c in valid_codes for c in cited) if cited else False
        result["retrieved_clauses"] = [c["code"] for c in chunks]
        result["confidence"] = confidence
        result["predicted_class"] = defect_class
        result["low_confidence_trigger"] = low_conf
        result["_raw"] = raw
        return result

    @staticmethod
    def _parse_json(raw: str):
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        return {"fault_summary": raw[:200], "possible_causes": [], "check_steps": [],
                "cited_clauses": [], "need_human_review": True, "parse_failed": True}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="端到端排障 pipeline")
    ap.add_argument("--class", dest="defect_class", default="crazing")
    ap.add_argument("--confidence", type=float, default=0.85)
    ap.add_argument("--query", default="")
    args = ap.parse_args()
    p = Pipeline()
    r = p.run(args.defect_class, args.confidence, args.query)
    r.pop("_raw", None)
    print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
