"""SOP 检索：bge 向量 + BM25 关键词 + 混合(RRF)，召回 top-k。

- 切块：按「##」标题切，超长块再按 ~300 字 + 50 字重叠二次切。
- 向量：bge-small-zh-v1.5（CPU/GPU 自适应，GPU 与训练分阶段跑）。
- BM25：jieba 分词。
- 混合：RRF（倒数秩融合，k=60），兼顾语义与精确词（条款号/工艺术语）。
- 索引落盘到 models/faiss_index/，避免每次重建。

用法：
    python src/rag/retrieve.py --build                    # 建索引
    python src/rag/retrieve.py --query "裂纹 成因" --class crazing   # 单条查询
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

# 索引与模型已本地缓存，强制离线避免每次联网探测可选配置导致 SSL 报错
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, RRF_K = 300, 50, 3, 60


def split_chunks(text: str, code: str, cls: str, title: str):
    """按 ## 标题切块，超长再按字数+重叠切。"""
    sections = re.split(r"\n(?=## )", text)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(sec) <= CHUNK_SIZE:
            parts = [sec]
        else:
            parts, start = [], 0
            while start < len(sec):
                end = min(start + CHUNK_SIZE, len(sec))
                parts.append(sec[start:end])
                if end == len(sec):
                    break
                start = end - CHUNK_OVERLAP
        for part in parts:
            chunks.append({
                "text": part, "code": code, "class": cls, "title": title,
                # 头部拼条款号和标题，利于 BM25 精确命中
                "bm25_text": f"{code} {title} {part}",
            })
    return chunks


def load_chunks(kb_dir: Path):
    chunks = []
    for md in sorted(kb_dir.glob("KB-*.md")):
        text = md.read_text(encoding="utf-8")
        code = md.stem
        title_match = re.search(r"^#\s+\S+\s+(.+)$", text, re.M)
        title = title_match.group(1).strip() if title_match else code
        cls_match = re.search(r"\*\*适用缺陷\*\*：(\w+)", text)
        cls = cls_match.group(1) if cls_match else "general"
        chunks.extend(split_chunks(text, code, cls, title))
    return chunks


def tokenize(text: str):
    return [w for w in jieba.cut(text) if w.strip()]


def build(kb_dir: Path, index_dir: Path):
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(kb_dir)
    print(f"切块 {len(chunks)} 个（来自 {len(list(kb_dir.glob('KB-*.md')))} 篇 SOP）")

    print(f"加载向量模型 {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["bm25_text"] for c in chunks]
    emb = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")

    index = faiss.IndexFlatIP(emb.shape[1])  # 归一化后内积=余弦
    index.add(emb)
    faiss.write_index(index, str(index_dir / "faiss.index"))

    bm25_corpus = [tokenize(t) for t in texts]
    payload = {
        "model": MODEL_NAME, "chunks": chunks,
        "bm25_corpus": bm25_corpus,
        "emb_shape": list(emb.shape),
    }
    (index_dir / "payload.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"索引已存 {index_dir}：faiss {emb.shape}, BM25 {len(bm25_corpus)} 条")


def rrf_fuse(vec_ranks, bm25_ranks, k=RRF_K):
    """RRF: score(d) = Σ 1/(k+rank)。rank 从 1 起。"""
    scores = {}
    for rank, idx in enumerate(vec_ranks, 1):
        scores[idx] = scores.get(idx, 0) + 1 / (k + rank)
    for rank, idx in enumerate(bm25_ranks, 1):
        scores[idx] = scores.get(idx, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


class Retriever:
    def __init__(self, index_dir: Path):
        self.index = faiss.read_index(str(index_dir / "faiss.index"))
        payload = json.loads((index_dir / "payload.json").read_text(encoding="utf-8"))
        self.chunks = payload["chunks"]
        self.bm25 = BM25Okapi(payload["bm25_corpus"])
        self.model = SentenceTransformer(payload["model"])

    def retrieve(self, query: str, defect_class: str | None = None, top_k: int = TOP_K):
        # 查询前拼类别中文线索，提升同类召回
        cls_hint = {"crazing": "裂纹", "inclusion": "夹杂", "patches": "斑块",
                    "pitted_surface": "点蚀", "rolled-in_scale": "氧化皮压入",
                    "scratches": "划痕"}.get(defect_class, "")
        q = f"{cls_hint} {query}".strip()

        qv = self.model.encode([q], normalize_embeddings=True).astype("float32")
        vec_scores, vec_idx = self.index.search(qv, top_k * 3)
        vec_ranks = [int(i) for i in vec_idx[0] if i >= 0]

        bm25_scores = self.bm25.get_scores(tokenize(q))
        bm25_ranks = np.argsort(bm25_scores)[::-1][: top_k * 3].tolist()

        fused = rrf_fuse(vec_ranks, bm25_ranks)
        # 同类别优先：命中所预测缺陷类或 general 的排前面，但保留 RRF 顺序作为次要依据
        if defect_class:
            order = {idx: r for r, idx in enumerate(fused)}
            fused.sort(key=lambda i: (
                self.chunks[i]["class"] not in (defect_class, "general"),
                order[i],
            ))
        # 按条款号去重：同一篇 SOP 的不同块只保留最高秩的一个，避免引用重复
        result, seen = [], set()
        for i in fused:
            code = self.chunks[i]["code"]
            if code in seen:
                continue
            seen.add(code)
            result.append({
                "code": code,
                "title": self.chunks[i]["title"],
                "class": self.chunks[i]["class"],
                "text": self.chunks[i]["text"],
                "rank": len(result) + 1,
            })
            if len(result) >= top_k:
                break
        return result


def main():
    ap = argparse.ArgumentParser(description="SOP 混合检索")
    ap.add_argument("--build", action="store_true", help="建索引")
    ap.add_argument("--query", help="查询串")
    ap.add_argument("--class", dest="defect_class", help="缺陷类别（用于类别优先）")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    kb_dir = root / "docs" / "kb"
    index_dir = root / "models" / "faiss_index"

    if args.build or not (index_dir / "faiss.index").exists():
        build(kb_dir, index_dir)

    if args.query:
        ret = Retriever(index_dir)
        results = ret.retrieve(args.query, args.defect_class, args.top_k)
        print(f"\n查询: {args.query} (class={args.defect_class})")
        for r in results:
            print(f"  [{r['rank']}] {r['code']} {r['title']} ({r['class']})")
            print(f"      {r['text'][:90].replace(chr(10),' ')}...")


if __name__ == "__main__":
    main()
