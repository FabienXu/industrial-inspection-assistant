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

本机：**Windows + GTX 1650（4GB）+ Miniconda + VS Code**。有独显就走单卡训练，ResNet18 + 224×224 在 4GB 显存下 batch 16~32 可跑。Day 1 体检脚本只用标准库，任何环境都能跑。

```bash
# 用 Miniconda 建独立环境，别污染 base
conda create -n neu-inspect python=3.10 -y
conda activate neu-inspect

# GPU 版 torch：按驱动支持的 CUDA 版本二选一（驱动较新选 cu121，保守选 cu118）
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 校验：应输出 True 和 GTX 1650
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# 其余基础依赖
python -m pip install timm scikit-learn pandas numpy pillow opencv-python matplotlib tqdm pyyaml

# RAG 依赖（后续阶段）
python -m pip install faiss-cpu rank-bm25 sentence-transformers openai streamlit pypdf beautifulsoup4 requests jieba
```

> 纯 CPU 兜底：若 `torch.cuda.is_available()` 为 False，把 torch 安装源换成 `https://download.pytorch.org/whl/cpu`。所有训练/检索脚本统一写 `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`，两套环境都能跑。GTX 1650 若驱动过旧不支持 cu121，选 cu118 或先更新驱动。

API Key 只写在本地 `.env`（参考 `.env.example`），不要提交。

## 数据实际情况（2026-12-18 体检确认）

数据在外部路径 `D:\Project\NEU_DET_project\NEU surface defect database`，用 `--data-dir` 直接读，不复制进工作区。

- 官网图片库把 6 类**平铺在一个文件夹**，靠文件名前缀区分，格式是 200×200 8bit 灰度 BMP：
  `Cr`=crazing、`In`=inclusion、`Pa`=patches、`PS`=pitted_surface、`RS`=rolled-in_scale、`Sc`=scratches
- 6 类各 300 张，共 1800 张 —— **数据完整**。
- **没有 VOC XML 标注**。因此「XML 框裁剪 ROI 再分类」的消融实验暂缓；整图分类不受影响。若后续要做消融，需另外获取标注文件。
- 发现 1 组完全重复图：`Pa_101.bmp` 与 `Pa_105.bmp`（MD5 相同）。

## Day 1：数据体检

```bash
python src/data/inspect_dataset.py --data-dir "D:/Project/NEU_DET_project/NEU surface defect database"
# 结果写入 results/data_check.json
```

零第三方依赖，只解析文件头 + 按前缀分类。检查项：图片总数、每类张数、尺寸分布、灰度/位深、MD5 重复图、XML 是否存在、异常文件名。

## 已知注意事项

- NEU-DET 随机分层划分可能把**同源近似图**分到不同子集（已实测到 1 组重复图），准确率会偏乐观；README 与评测结论里会主动说明，划分时对重复图按同源处理（同组只进一个子集）。
- `docs/kb/` 中的 SOP 为公开资料整理 + LLM 辅助生成初稿并人工校对的**合成 SOP**，仅用于演示检索与引用链路，不作为现场维修依据。
- 所有实验指标必须落到 `results/`，对话里的数字不算交付。

## 分工

| 负责方 | 内容 |
| --- | --- |
| WorkBuddy | 目录脚手架、环境命令、数据体检、可视化出图、文档清洗、FAISS/检索样板、API 封装、Streamlit、README、报错修复 |
| 用户 | 数据划分、训练与调参、评测脚本、黄金测试集、Prompt 模板、消融设计与结论 |

## 进度

- [x] Day 1 脚手架 + 数据体检脚本（待数据到位后运行确认）
- [ ] Day 2 数据划分与整图训练基线
- [ ] Day 3 ROI 消融 + 混淆矩阵/每类 F1
- [ ] Day 4 SOP 知识库与检索（BM25 / FAISS / 混合）
- [ ] Day 5 LLM API 封装 + JSON 输出 + 人工复核规则
- [ ] Day 6 黄金集评测（命中率/引用准确率/幻觉率/JSON 合法率）
- [ ] Day 7 Streamlit 界面 + README 收尾
