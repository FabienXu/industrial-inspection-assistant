"""Streamlit 演示：工业缺陷检测与 RAG 智能排障助手。

演示流程：
1. 侧栏选择缺陷类别（模拟视觉模型输出）或直接上传一张缺陷图片。
2. 设置置信度，触发 RAG 排障。
3. 展示结构化 JSON 报告 + 引用 SOP 条款 + 转人工提示。
4. 展示视觉侧与 RAG 侧的实测指标。

启动：streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.app.pipeline import Pipeline  # noqa: E402

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLS_CN = {"crazing": "裂纹", "inclusion": "夹杂", "patches": "斑块",
          "pitted_surface": "点蚀表面", "rolled-in_scale": "氧化皮压入", "scratches": "划痕"}

st.set_page_config(page_title="工业缺陷检测与RAG排障助手", page_icon="🏭", layout="wide")
st.title("工业设备/产线缺陷检测与 RAG 智能排障助手")
st.caption("确定性判别（ResNet18）与知识推理（RAG+LLM）解耦 · 合成SOP仅供演示")

tab1, tab2 = st.tabs(["🔍 智能排障", "📊 项目指标"])

with tab1:
    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("① 视觉判别结果（模拟输入）")
        mode = st.radio("输入方式", ["选择缺陷类别", "上传缺陷图片"])
        if mode == "选择缺陷类别":
            cls = st.selectbox("预测类别", CLASSES, format_func=lambda c: f"{c}（{CLS_CN[c]}）")
        else:
            uploaded = st.file_uploader("上传钢材表面图片", type=["bmp", "jpg", "png"])
            cls = st.selectbox("（演示）指定预测类别", CLASSES, format_func=lambda c: f"{c}（{CLS_CN[c]}）")
            if uploaded:
                st.image(uploaded, caption="上传图片", use_container_width=True)
        conf = st.slider("模型置信度", 0.0, 1.0, 0.85, 0.01)
        query = st.text_input("排障问题（可留空）", placeholder="如：这类缺陷的典型成因是什么？")
        run = st.button("生成排障报告", type="primary")

    with col2:
        st.subheader("② RAG 排障报告")
        if run:
            if conf < 0.6:
                st.warning(f"⚠️ 置信度 {conf:.2f} < 0.6，将强制转人工复核")
            with st.spinner("检索 SOP 并生成报告..."):
                try:
                    pipe = Pipeline()
                    result = pipe.run(cls, conf, query)
                    result.pop("_raw", None)
                    st.json(result)
                    st.markdown("**引用条款（点击可在 docs/kb/ 查看原文）**")
                    for code in result.get("cited_clauses", []):
                        kb_file = ROOT / "docs" / "kb" / f"{code}.md"
                        if kb_file.exists():
                            with st.expander(f"{code} — {kb_file.stem}"):
                                st.markdown(kb_file.read_text(encoding="utf-8"))
                    if result.get("need_human_review"):
                        st.error("🔔 本报告已标记「需人工复核」，请勿直接用于现场决策。")
                    else:
                        st.success("✅ 报告生成完成（合成 SOP，仅供演示）")
                except Exception as e:
                    st.error(f"运行失败：{e}")
        else:
            st.info("左侧设置类别与置信度，点击「生成排障报告」。")

with tab2:
    st.subheader("视觉侧：迁移学习增益")
    st.metric("ResNet18 预训练 test acc", "88.3%", "+2.2pt vs 从零")
    st.metric("macro-F1", "86.9%", "+2.1pt vs 从零")
    st.caption("控制变量：样本/划分/seed/轮数/lr/增强全一致，唯一变量=是否用 ImageNet 预训练")
    st.divider()
    st.subheader("RAG 侧：有/无 RAG 对比")
    st.metric("SOP 命中率", "100%", "+13.3pt vs 无RAG 86.7%")
    st.metric("JSON 合法率", "100%")
    st.metric("引用准确率", "100%")
    st.metric("幻觉率", "0%")
    st.caption("30 条合成黄金集；无RAG命中按特有关键词严判，有RAG按引用条款判定")
    st.divider()
    st.subheader("消融尝试（诚实记录）")
    st.info("ROI（XML最大框裁剪）相对整图 macro-F1 仅 +0.0007 —— 钢材缺陷是纹理型任务，"
            "裁小块再放大引入失真，抵消去背景收益。此结论已记录，不作为增益项。")
