# 工业设备/产线缺陷检测与 RAG 智能排障助手

面向「大模型算法工程师（工业互联网方向）」的可复现个人项目。核心架构：**确定性判别**与**知识推理**解耦——

- **视觉侧**：ResNet18 迁移学习做钢材表面缺陷整图分类，输出类别 + 置信度。
- **知识侧**：RAG + LLM API 检索工艺 SOP，生成带引用条款号的结构化排障报告；低置信度自动转人工复核。

不做预训练/大模型训练，单卡或纯 CPU 可跑通。所有指标实测落盘于 `results/`，不编造。

## 目录结构

```
industrial-inspection-assistant/   # 项目根目录（git 在此）
├── data/
│   ├── raw/                 # NEU-DET 原始（.gitignore，实际数据在上一级）
│   ├── processed/           # 划分 csv + golden_set.json
│   └── annotations/         # 1800 个 VOC XML（前缀重命名）
├── docs/kb/                 # 27 篇合成 SOP（KB-001~027）+ manifest.json
├── src/
│   ├── data/                # inspect_dataset.py, prepare_annotations.py, split.py
│   ├── vision/              # train.py, train_roi.py, train_scratch.py
│   ├── rag/                 # generate_kb.py, retrieve.py
│   ├── app/                 # pipeline.py
│   └── eval/                # golden_set.py, run_eval.py
├── models/                  # 权重 + faiss 索引（.gitignore）
├── results/                 # 所有指标 json/csv + 混淆矩阵 png
├── app.py                   # Streamlit 演示界面
├── requirements.txt / .env.example / 踩坑日志.md / README.md
```

## 环境与安装

本机：Windows + GTX 1650（4GB）+ Miniconda + VS Code，驱动 576.02 / CUDA 12.9。

```bash
conda create -n neu-inspect python=3.11 -y && conda activate neu-inspect
# 解释器：C:\Users\Fabien\.conda\envs\neu-inspect\python.exe

# torch（CUDA 版，Turing sm_75 兼容 cu121）
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
# 基础 + RAG 依赖
python -m pip install timm scikit-learn pandas numpy pillow opencv-python matplotlib tqdm pyyaml
python -m pip install faiss-cpu rank-bm25 "sentence-transformers==3.4.1" "transformers==4.49.0" openai streamlit jieba python-dotenv
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"  # True / GTX 1650
```

> **版本坑**：sentence-transformers 6.x / transformers 5.x 与 torch 2.5.1 不兼容（import 报 `nn not defined`），必须锁 3.4.1 / 4.49.0。
> **CPU 兜底**：无 GPU 时把 torch 换 cpu 源；所有脚本已写 `device = cuda if available else cpu`。

API Key 写入 `.env`（参考 `.env.example`，已在 .gitignore，不进仓库）：
```
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-xxx
CONFIDENCE_THRESHOLD=0.6
TOP_K=3
```

## 数据情况（实测确认）

- NEU-DET 官网图片库 6 类各 300 张、共 1800 张，200×200 8bit 灰度 BMP，平铺在一个文件夹靠前缀区分：`Cr`=crazing、`In`=inclusion、`Pa`=patches、`PS`=pitted_surface、`RS`=rolled-in_scale、`Sc`=scratches。**数据完整**。
- 官网不带标注；从 Zenodo（records/21867307）导入同源 VOC XML，抽样像素对比 MAE<2 确认同一批图。1800 个 XML 前缀重命名后存 `data/annotations/`，全量校验 1800/1800 配对、0 尺寸不符、0 异常框。
- 1 组完全重复图 `Pa_101`/`Pa_105`（MD5 相同），划分时绑在同一子集防泄漏。

## 完整结果与复现

### 1. 数据划分（seed=42，分层 8:1:1）

```bash
python src/data/split.py --data-dir "../NEU surface defect database"
```
每类 240/30/30，合计 **1440/180/180**；重复图绑在 train。结果：`results/split_report.json`。

### 2. 视觉侧：迁移学习增益（主对比）

```bash
python src/vision/train.py --epochs 10 --batch-size 32          # 预训练
python src/vision/train_scratch.py --epochs 10 --batch-size 32  # 从零对照
```

| 模型 | test acc | macro-F1 | 收敛 |
| --- | --- | --- | --- |
| ResNet18 + ImageNet 预训练 | **88.3%** | **86.9%** | 3 轮饱和 |
| ResNet18 从零训练 | 86.1% | 84.8% | 10 轮才收敛 |
| **增益** | **+2.2pt** | **+2.1pt** | — |

控制变量：样本/划分/seed/轮数/lr/增强/模型结构全一致，唯一变量=是否用预训练。混淆矩阵见 `results/cm_full.png`，每类 F1、指标见 `results/train_full.json`、`results/ablation_pretrain.json`。

### 3. 消融尝试（诚实记录，非增益项）

```bash
python src/vision/train_roi.py --epochs 10 --batch-size 32
```
ROI（XML 最大框裁剪）相对整图 macro-F1 仅 **+0.0007**，scratches 反降。**根因**：实测框面积中位仅占整图 17%，钢材缺陷是纹理型任务，ResNet 卷积本就聚焦局部纹理、均匀背景干扰小；裁小图再放大到 224 引入纹理失真，抵消去背景收益。作为"失败的消融尝试"记录于 `results/ablation_roi.json` 和踩坑日志——面试讲"做过哪些无效尝试"时用。

### 4. RAG 侧：有/无 RAG 对比

```bash
python -m src.rag.generate_kb                          # 27 篇合成 SOP
python src/rag/retrieve.py --build                     # FAISS + BM25 索引（162 块/512维）
python -m src.eval.golden_set                          # 30 条合成黄金集
python -m src.eval.run_eval                            # 60 次 API 调用评测
```

| 指标 | 无 RAG | 有 RAG |
| --- | --- | --- |
| SOP 命中率 | 86.7% | **100%**（+13.3pt） |
| JSON 合法率 | 100% | 100% |
| 引用准确率 | — | 100%（条款号白名单校验） |
| 幻觉率 | 0% | 0% |
| 低置信转人工召回 | 100% | 100%（代码层硬规则） |

**评测口径（如实说明）**：30 条合成黄金集；无 RAG 的 SOP 命中按"特有关键词"严判（排除通用词），有 RAG 按引用条款是否命中期望判定——两者口径不同，仅作趋势参考。JSON/引用/幻觉满分是强约束（response_format=json_object）+ 条款号白名单校验 + 硬规则覆盖的结果，是系统可靠性证明，不代表任务难度。明细 `results/rag_eval_detail.csv`。

检索库：bge-small-zh-v1.5 向量 + jieba BM25 + RRF 混合（k=60），同类别优先、按条款号去重。

### 5. 演示界面

```bash
streamlit run app.py
```
选择类别/上传图 → 设置信度 → 生成带引用的排障报告；低置信度强制转人工。另含项目指标看板。

## 关键原理（面试讲解）

- **迁移学习**：ImageNet 预训练卷积核已学会边缘/纹理/形状先验，工业缺陷图仅 1800 张，微调比从头训收敛快、泛化好——+2.2pt 是量化证据。
- **ROI 消融的教训**：并非"裁掉背景一定更好"。当缺陷本身是纹理型、背景均匀时，CNN 的局部感受野已天然聚焦，裁剪+放大反而失真。**能讲清为什么失败，比硬凑一个提升更有说服力**。
- **混合检索**：向量擅长语义相近（"龟裂"≈"裂纹"），BM25 擅长精确词（条款号 KB-xxx、工艺术语），RRF 融合互补，召回更稳。
- **RAG 降幻觉**：把召回 SOP 原文塞进 Prompt 并要求引用条款号，输出被锚定在证据上；再用白名单校验拦截编造的条款号。
- **置信度阈值**：低于 0.6 在**代码层**强制转人工，不让 LLM 推翻——把模型不确定性显式暴露给业务，是工程判断而非纯算法。

## 已知注意事项

- NEU-DET 随机分层可能把同源近似图分到不同子集（已实测 1 组重复图），准确率偏乐观；已对重复图按同源处理，并主动在结论中说明。
- `docs/kb/` 的 SOP 与黄金集均为**合成数据**（公开资料整理 + LLM 辅助生成），仅演示检索/引用链路，不作为现场维修依据。
- 所有实验指标必须落到 `results/`，对话里的数字不算交付。

## 分工

| 负责方 | 内容 |
| --- | --- |
| WorkBuddy（主导） | 数据划分、训练调参、评测、Prompt、消融设计、脚手架、检索/API 封装、Streamlit、README、报错修复 |
| 用户（审核） | 核对黄金集、提供 LLM API key、理解关键原理（面试讲解） |

## 进度

- [x] Day 1 脚手架 + 数据体检 + XML 标注导入（1800 配对）
- [x] Day 2 数据划分（1440/180/180）+ 环境搭建（GPU 实测可用）
- [x] Day 2 视觉侧：预训练基线 88.3%/86.9%、从零对照、ROI 消融（诚实记录）
- [x] Day 3 RAG：27 篇 SOP + 混合检索 + pipeline + 评测（SOP 命中 86.7%→100%）
- [x] Day 4 Streamlit 演示界面
- [ ] 简历更新 + GitHub 提交
