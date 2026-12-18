# 工业设备/产线缺陷检测与 RAG 智能排障助手

面向「大模型算法工程师（工业互联网方向）」的可复现个人项目。把**确定性判别**与**知识推理**拆开：

- **视觉侧**：ResNet18 迁移学习做钢材表面缺陷整图分类，输出类别 + 置信度；另做「XML 框裁剪 ROI 再分类」消融。
- **知识侧**：RAG + LLM API 检索工艺 SOP，生成带引用条款号的结构化巡检报告；低置信度自动转人工复核。

不做预训练/大模型训练，单卡或纯 CPU 可跑通。

## 目录结构

```
industrial-inspection-assistant/   # 本工作区即项目根目录
├── data/raw/              # NEU-DET 原始（.gitignore）
├── data/processed/        # 划分后的 csv
├── docs/kb/               # SOP Markdown（合成条款，带 KB-xxx 编号）
├── src/data/              # inspect_dataset.py, split.py
├── src/vision/            # train.py, evaluate.py
├── src/rag/               # build_index.py, retrieve.py
├── src/app/               # pipeline.py
├── src/eval/              # run_eval.py
├── models/                # 权重（.gitignore）
├── results/               # 指标 json/csv、混淆矩阵图
├── app.py                 # Streamlit（待建）
├── requirements.txt
├── .env.example
├── 踩坑日志.md
└── README.md
```

## 环境与安装

本机：**Windows + GTX 1650（4GB）+ Miniconda + VS Code**，驱动 576.02 / CUDA 12.9。已建好专用环境：

```bash
conda create -n neu-inspect python=3.11 -y        # 已执行
conda activate neu-inspect
# 解释器路径（VS Code 里选这个）:
# C:\Users\Fabien\.conda\envs\neu-inspect\python.exe
```

torch 用 CUDA 版（GTX 1650 为 Turing sm_75，cu121 轮子兼容）：

```bash
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # 应为 True / GTX 1650

# 其余基础依赖
python -m pip install timm scikit-learn pandas numpy pillow opencv-python matplotlib tqdm pyyaml

# RAG 依赖（后续阶段）
python -m pip install faiss-cpu rank-bm25 sentence-transformers openai streamlit pypdf beautifulsoup4 requests jieba
```

> 纯 CPU 兜底：若 `torch.cuda.is_available()` 为 False，把 torch 安装源换成 `https://download.pytorch.org/whl/cpu`。所有训练/检索脚本统一写 `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`，两套环境都能跑。

API Key 只写在本地 `.env`（参考 `.env.example`），不要提交。

## 数据实际情况（2026-12-18 体检确认）

项目根目录是 `industrial-inspection-assistant/`，数据文件夹在它的**上一级** `../NEU surface defect database/`，用 `--data-dir` 直接读，不复制进工作区。这样换机器/换盘符不用改代码。

- 官网图片库把 6 类**平铺在一个文件夹**，靠文件名前缀区分，格式是 200×200 8bit 灰度 BMP：
  `Cr`=crazing、`In`=inclusion、`Pa`=patches、`PS`=pitted_surface、`RS`=rolled-in_scale、`Sc`=scratches
- 6 类各 300 张，共 1800 张 —— **数据完整**。
- 官网图片库**不带标注**，但已从 Zenodo（records/21867307）导入同源 VOC XML 标注：抽样像素对比 MAE < 2，确认与本地 BMP 是同一批图、序号一一对应。1800 个 XML 按前缀重命名后存于 `data/annotations/`（`crazing_1.xml` → `Cr_1.xml`），全量校验 1800/1800 配对、0 尺寸不符、0 异常框。**ROI 消融可做**。
- 发现 1 组完全重复图：`Pa_101.bmp` 与 `Pa_105.bmp`（MD5 相同，标注略有差别），划分时须绑在同一子集。

## Day 2：数据划分

```bash
python src/data/split.py --data-dir "../NEU surface defect database"   # seed=42，可 --seed 改
# 输出 data/processed/{split,train,val,test}.csv + results/split_report.json
```

分层 8:1:1、固定种子、MD5 重复图按同源绑在同一子集。实测结果：

| 类别 | train | val | test |
| --- | --- | --- | --- |
| 6 类各 | 240 | 30 | 30 |
| 合计 | 1440 | 180 | 180 |

`Pa_101/Pa_105`（MD5 相同）绑在 train，避免泄漏。CSV 里路径统一为相对项目根，换机器不改代码。所有后续实验只读这几个 CSV，保证划分一致。

## Day 1：数据体检

```bash
python src/data/inspect_dataset.py --data-dir "../NEU surface defect database"
# 结果写入 results/data_check.json
```

零第三方依赖，只解析文件头 + 按前缀分类。检查项：图片总数、每类张数、尺寸分布、灰度/位深、MD5 重复图、XML 是否存在、异常文件名。

### 标注导入与校验

```bash
python src/data/prepare_annotations.py --zip "<Zenodo NEU-DET.zip>" --image-dir "../NEU surface defect database" --out-dir data/annotations
# 结果写入 results/annotations_check.json
```

从 Zenodo 的 VOC XML 按前缀重命名导入 `data/annotations/`，全量校验配对/尺寸/异常框。结果：1800/1800 配对，0 异常，ROI 消融可做。

## 已知注意事项

- NEU-DET 随机分层划分可能把**同源近似图**分到不同子集（已实测到 1 组重复图），准确率会偏乐观；README 与评测结论里会主动说明，划分时对重复图按同源处理（同组只进一个子集）。
- `docs/kb/` 中的 SOP 为公开资料整理 + LLM 辅助生成初稿并人工校对的**合成 SOP**，仅用于演示检索与引用链路，不作为现场维修依据。
- 所有实验指标必须落到 `results/`，对话里的数字不算交付。

## 分工

| 负责方 | 内容 |
| --- | --- |
| WorkBuddy（主导） | 数据划分、训练与调参、评测脚本、Prompt 模板、消融设计、脚手架、可视化、检索/API 封装、Streamlit、README、报错修复 |
| 用户（审核） | 核对黄金测试集、提供 LLM API key、看懂关键原理（面试要讲） |

## 进度

- [x] Day 1 脚手架 + 数据体检脚本 + XML 标注导入（1800 配对）
- [x] Day 2 数据划分（1440/180/180，重复图绑 train）；环境搭建（GPU 实测可用）
- [x] Day 2 整图训练基线 ResNet18（test acc 88.3% / macro-F1 86.9%，10 轮，best epoch 3）
- [ ] Day 3 ROI 消融 + 混淆矩阵/每类 F1
- [ ] Day 4 SOP 知识库与检索（BM25 / FAISS / 混合）
- [ ] Day 5 LLM API 封装 + JSON 输出 + 人工复核规则
- [ ] Day 6 黄金集评测（命中率/引用准确率/幻觉率/JSON 合法率）
- [ ] Day 7 Streamlit 界面 + README 收尾
